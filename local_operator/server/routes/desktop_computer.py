"""Authenticated Desktop API routes for Local Operator Computer (``proto: 1``).

Endpoints (all gated by ``Depends(require_desktop)``):
* ``GET  /v1/desktop/computer/status`` — strictly read-only companion liveness,
  staged bundle verification, and live ``/status`` snapshot (never launches or
  prompts).
* ``POST /v1/desktop/computer/session`` — probe or get-or-create the one durable
  local shortcut session for a conservative UI binding.  ``root_key`` names a
  resolved-config-root SHA-256 cache namespace (not a secret/auth boundary);
  ``revision`` identifies one persisted create generation.  Record reuse answers
  ``created=false, replayed=false``; only an actual create-receipt replay answers
  ``replayed=true``.  A fresh probe returns ``session_id=null, revision=''`` and
  performs zero writes.
* ``GET  /v1/desktop/computer/blocklist`` — list user-blocked app IDs alongside
  the companion's own non-overridable controls.
* ``POST /v1/desktop/computer/blocklist`` — add an app ID to the user block
  list (``authority="operator_ui"``; V7 voice authority refused).
* ``DELETE /v1/desktop/computer/blocklist/{app_id}`` — remove an app ID from
  the user block list (companion's own controls refused with HTTP 403).
* ``GET  /v1/desktop/computer/apps`` — strictly read-only query of live
  companion ``/apps`` (never launches the companion).
* ``POST /v1/desktop/computer/permissions/guide`` — inspects live OS
  permissions and immediately opens the native Drag-to-Settings guide for the
  first missing permission.
* ``POST /v1/desktop/computer/permissions/approve-and-guide`` — compatibility
  alias for OS permission guidance only (never grants or stores per-app
  approvals; companion's own ``app_id`` refused with HTTP 403).
* ``GET  /v1/desktop/computer/workers`` — list live workers across active
  sessions for Desktop UI peering.
* ``GET  /v1/desktop/computer/workers/{worker_id}`` — inspect one worker and
  query its redacted JSONL trajectory (``from_step``, ``to_step``, ``tail``,
  ``after_seq``).
* ``POST /v1/desktop/computer/workers/{worker_id}/steer`` — mid-flight
  ``instruct`` / ``pause`` / ``resume`` / ``cancel`` steer.
* ``POST /v1/desktop/computer/workers/{worker_id}/stop`` — cancel worker and
  release its desktop lease.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from local_operator.atomic_files import is_link
from local_operator.computer_use import session_registry
from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    companion_path_candidates,
    discover_companion_path,
    verify_staged_companion,
)
from local_operator.computer_use.policy import (
    COMPANION_OWN_APP_IDS,
    COMPANION_OWN_APP_PREFIXES,
    ComputerPolicyStore,
    PolicyError,
    VoicePolicyForbiddenError,
    is_hard_denied_app,
    normalize_app_id,
    validate_app_id,
)
from local_operator.computer_use.protocol import ErrorCode, PermissionName
from local_operator.computer_use.worker import (
    SteerCommand,
    find_live_worker,
    list_live_controllers,
)
from local_operator.paths import config_dir
from local_operator.resume import (
    ORIGIN_COMPUTER_COPILOT,
    mark_session_origin,
    session_origin,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.retire import DaemonRetiring
from local_operator.server.routes.desktop_sessions import (
    RUNTIME_BUSY_RETRY_AFTER_MS,
    CreateSession,
    DraftModel,
)
from local_operator.server.routes.desktop_sessions import (
    _create_session_impl as create_desktop_session,
)
from local_operator.server.routes.desktop_sessions import create_receipt_key
from local_operator.server.routes.desktop_sessions import host as desktop_host
from local_operator.server.routes.desktop_sessions import receipts as desktop_receipts
from local_operator.server.routes.desktop_sessions import reply as desktop_reply
from local_operator.server.utils.desktop_receipts import (
    ReceiptStoreIdentityError,
    ReceiptStoreSafetyError,
)
from local_operator.server.utils.desktop_sessions import (
    RESIDENT_PIN_DEFAULT_TTL_S,
    RESIDENT_PIN_MAX_TTL_S,
    RESIDENT_PIN_MIN_TTL_S,
    DesktopSessions,
    write_desktop_marker,
)
from local_operator.server.utils.executors import run_interactive
from local_operator.session.retention import (
    COMPUTER_SHAPE,
    DESKTOP_SHAPE_KEY,
    ComputerOriginError,
    validate_computer_origin,
)
from local_operator.wakes.lock import WakeLockBusy, WakeLockUnavailable

logger = logging.getLogger("local_operator.server.routes.desktop_computer")

router = APIRouter(
    tags=["Computer"],
    dependencies=[Depends(require_desktop)],
)


def _config_root(request: Request) -> Path:
    cfg = getattr(request.app.state, "config_dir", None)
    if cfg is not None:
        return Path(cfg)
    manager = getattr(request.app.state, "config_manager", None)
    if manager is not None and getattr(manager, "config_dir", None) is not None:
        return Path(manager.config_dir)
    return config_dir()


class BlockAppBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str = Field(min_length=1, max_length=256)
    authority: str = "operator_ui"


class WorkerSteerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: SteerCommand
    instruction: str | None = Field(default=None, max_length=4096)
    steer_id: str | None = Field(default=None, min_length=1, max_length=128)


class ComputerPrewarmBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    binding: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        pattern=session_registry.BINDING_PATTERN,
    )
    include_observation: bool = True


class PermissionGuideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_permissions: list[PermissionName] = Field(default_factory=lambda: ["accessibility"])
    session_id: str | None = None


class ApproveAndGuideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = None
    # Ignored legacy field retained for wire compatibility with older clients.
    scope: str | None = None
    required_permissions: list[PermissionName] = Field(default_factory=lambda: ["accessibility"])


class ComputerSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binding: str = Field(
        min_length=1,
        max_length=64,
        pattern=session_registry.BINDING_PATTERN,
    )
    create: StrictBool
    cwd: str = Field(default="~", min_length=1, max_length=4096)
    model: DraftModel | None = None


class ComputerSessionResult(BaseModel):
    """The UI's revocable ``(root_key, binding, revision)`` cache identity."""

    session_id: str | None
    binding: str
    root_key: str = Field(pattern=r"^[a-f0-9]{64}$")
    revision: str = Field(pattern=r"^$|^[a-f0-9]{32}$")
    created: bool
    replayed: bool


class ComputerResidentBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binding: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        pattern=session_registry.BINDING_PATTERN,
    )
    cwd: str = Field(default="~", min_length=1, max_length=4096)
    model: DraftModel | None = None
    lease_ttl_s: float = Field(
        default=RESIDENT_PIN_DEFAULT_TTL_S,
        ge=RESIDENT_PIN_MIN_TTL_S,
        le=RESIDENT_PIN_MAX_TTL_S,
    )


class ComputerResidentResult(ComputerSessionResult):
    """Additive resident lease metadata layered over ``ComputerSessionResult``."""

    resident: bool = True
    warm_state: Literal["warm", "warming"] = "warming"
    lease_ttl_s: float
    lease_expires_at: float
    lease_expires_at_ms: int


class ComputerResidentReleaseResult(BaseModel):
    released: bool
    binding: str
    session_id: str | None = None


def _session_answer(
    root: Path,
    binding: str,
    record: session_registry.SessionRecord | None,
    session_id: str | None,
    *,
    created: bool = False,
    replayed: bool = False,
    cached_root_key: str | None = None,
) -> CRUDResponse[ComputerSessionResult]:
    return desktop_reply(
        ComputerSessionResult(
            session_id=session_id,
            binding=binding,
            root_key=(
                cached_root_key if cached_root_key is not None else session_registry.root_key(root)
            ),
            revision=record.revision if record is not None else "",
            created=created,
            replayed=replayed,
        )
    )


def _session_http_error(error: session_registry.SessionRegistryError) -> HTTPException:
    """Map typed refusals to code-only detail; no new user-facing copy."""

    detail: dict[str, Any] = {"code": error.code, "retryable": error.retryable}
    retry_after = error.retry_after_ms
    if retry_after is None and error.retryable:
        # Reuse the existing measured desktop-busy delay rather than inventing
        # a second retry cadence that could turn contention into a retry storm.
        retry_after = RUNTIME_BUSY_RETRY_AFTER_MS
    headers = None
    if retry_after is not None:
        detail["retry_after_ms"] = retry_after
        headers = {"Retry-After": str(max(1, (retry_after + 999) // 1000))}
    return HTTPException(error.status, detail, headers=headers)


def _pool_for(root: Path, request: Request):
    pool = desktop_host(request)
    if session_registry.canonical_root(pool.root) != session_registry.canonical_root(root):
        raise session_registry.SessionRegistryError("computer_session_owner_unknown")
    return pool


def _receipts_for(root: Path, request: Request):
    store = desktop_receipts(request)
    if session_registry.canonical_root(store.path.parent) != session_registry.canonical_root(root):
        raise session_registry.SessionRegistryError("computer_session_owner_unknown")
    return store


async def _claim_state(
    store: Any,
    key: str,
    *,
    expected_identity: tuple[int, int] | None = None,
    target: Any = None,
) -> str:
    try:
        return await run_interactive(
            target, store.claim_state, key, expected_identity=expected_identity
        )
    except ReceiptStoreIdentityError:
        raise session_registry.SessionRegistryError("computer_session_indeterminate") from None
    except ReceiptStoreSafetyError:
        raise session_registry.SessionRegistryError(
            "computer_session_receipt_unsafe", status=409, retryable=False
        ) from None
    except (sqlite3.Error, OSError, ValueError):
        raise session_registry.SessionRegistryError(
            "computer_session_receipt_unavailable", status=503, retryable=True
        ) from None


def _new_record(
    body: ComputerSessionBody,
    receipt_store: tuple[int, int] | None = None,
) -> session_registry.SessionRecord:
    return session_registry.new_record(
        body.binding,
        body.cwd,
        body.model.model_dump() if body.model is not None else None,
        receipt_store=receipt_store,
    )


def _create_body(record: session_registry.SessionRecord) -> CreateSession:
    """Rebuild byte-stable local input from the persisted first-use hints."""

    try:
        model = DraftModel.model_validate(record.model) if record.model is not None else None
        return CreateSession(request_id=record.request_id, cwd=record.cwd, model=model)
    except ValueError:
        raise session_registry.SessionRegistryError("computer_session_registry_corrupt") from None


def _ensure_computer_shape(root: Path, session_id: str, *, repair: bool) -> bool:
    """Validate Computer's additive shape and hidden origin, repairing only when allowed.

    Only a strict, otherwise ordinary marker with no shape is repairable. A
    foreign shape, hidden purpose, or unknown future field fails closed rather
    than being rewritten. With ``repair=False`` this entire path is read-only.

    Returns ``True`` when a legacy unmarked Computer directory was lazily
    migrated to :data:`ORIGIN_COMPUTER_COPILOT` so callers can evict cached
    sidebar verdicts immediately.
    """

    session_dir = root / "sessions" / session_id
    try:
        # Origin is checked before marker repair, classification, or returning
        # an id.  Only the explicit Computer allow-list is accepted.
        validate_computer_origin(session_dir)
    except ComputerOriginError:
        raise session_registry.SessionRegistryError("computer_session_origin") from None

    payload = session_registry.read_session_marker(root, session_id)
    if payload is None:
        return False
    known_fields = {"version", "cwd", "model", DESKTOP_SHAPE_KEY}
    if set(payload) - known_fields:
        raise session_registry.SessionRegistryError("computer_session_marker_shape")
    if payload.get(DESKTOP_SHAPE_KEY) != COMPUTER_SHAPE:
        if not repair or DESKTOP_SHAPE_KEY in payload:
            raise session_registry.SessionRegistryError("computer_session_marker_shape")
        try:
            write_desktop_marker(
                session_dir,
                Path(payload["cwd"]),
                model=payload.get("model"),
                shape=COMPUTER_SHAPE,
            )
        except OSError:
            raise session_registry.SessionRegistryError(
                "computer_session_marker_unavailable", status=503, retryable=True
            ) from None
        verified = session_registry.read_session_marker(root, session_id)
        if verified is None or verified.get(DESKTOP_SHAPE_KEY) != COMPUTER_SHAPE:
            raise session_registry.SessionRegistryError("computer_session_marker_shape")

    if not repair:
        return False

    # Lazily migrate legacy PR #5447 unmarked (or empty-origin) Computer
    # sessions to ORIGIN_COMPUTER_COPILOT so they disappear from user listings.
    if session_origin(session_dir) != ORIGIN_COMPUTER_COPILOT:
        mark_session_origin(session_dir, ORIGIN_COMPUTER_COPILOT)
        try:
            validate_computer_origin(session_dir)
        except ComputerOriginError:
            raise session_registry.SessionRegistryError("computer_session_origin") from None
        if session_origin(session_dir) != ORIGIN_COMPUTER_COPILOT:
            raise session_registry.SessionRegistryError("computer_session_origin")
        return True
    return False


def _notify_origin_migrated(request: Request, pool: Any, session_id: str) -> None:
    """Evict stale live-feed and sidebar verdicts after legacy origin migration."""
    feed = getattr(request.app.state, "desktop_feed", None)
    invalidate = getattr(feed, "invalidate_user_cache", None)
    if callable(invalidate):
        invalidate(session_id)
    bump = getattr(pool, "bump_list_epoch", None)
    if callable(bump):
        bump()


async def _after_create_failure(
    root: Path,
    store: Any,
    record: session_registry.SessionRecord,
    error: BaseException,
    *,
    target: Any = None,
) -> None:
    """Clear only a proven-unclaimed empty record; preserve every claimed one."""

    if record.receipt_store is None:
        # A legacy empty record has no proof of which store owned its claim.
        raise session_registry.SessionRegistryError("computer_session_indeterminate")
    state = await _claim_state(
        store,
        create_receipt_key(record.request_id, shape=COMPUTER_SHAPE),
        expected_identity=record.receipt_store,
        target=target,
    )
    if state == "missing":
        await run_interactive(target, session_registry.clear_record, root, record)
        return
    if isinstance(error, HTTPException):
        if state == "pending":
            raise session_registry.SessionRegistryError("computer_session_indeterminate") from None
        # A finished local create replay has no admissions left to fail.  An
        # HTTP refusal here therefore means the persisted body/receipt disagree.
        raise session_registry.SessionRegistryError("computer_session_receipt_conflict") from None


async def _ensure_locked(
    body: ComputerSessionBody,
    request: Request,
    root: Path,
    pool: Any,
    store: Any,
) -> CRUDResponse[ComputerSessionResult]:
    record = await run_interactive(request, session_registry.read_record, root, body.binding)
    replacement_used = False

    while True:
        if record is None:
            # Initialize and pin the store BEFORE publishing the first empty
            # binding.  Only this brand-new-binding branch may create a DB.
            identity = await run_interactive(request, store.initialize)
            record = _new_record(body, receipt_store=identity)
            await run_interactive(request, session_registry.write_record, root, record)

        if record.session_id is not None:
            # This branch is reachable only for create=true. Repair a legacy
            # dedicated record idempotently, then apply the same strict read as
            # a probe; revision, request id and receipt generation do not move.
            migrated = await run_interactive(
                request, _ensure_computer_shape, root, record.session_id, repair=True
            )
            if migrated:
                _notify_origin_migrated(request, pool, record.session_id)
            state = await run_interactive(
                request,
                session_registry.classify_session,
                root,
                record.session_id,
                pool.session_id_servable,
                expected_shape=COMPUTER_SHAPE,
            )
            if state == "valid":
                # Valid record reuse ignores all new cwd/model hints and is not
                # a receipt replay: no create route was called on this request.
                return _session_answer(root, body.binding, record, record.session_id)
            if replacement_used:
                raise session_registry.SessionRegistryError(
                    "computer_session_replacement_exhausted"
                )
            replacement_used = True
            previous = record
            # Confirmed deletion starts a NEW generation.  Neither its revision
            # nor request id may ever be reused by the replacement or a replay.
            identity = await run_interactive(request, store.initialize)
            record = _new_record(body, receipt_store=identity)
            await run_interactive(
                request, session_registry.write_record, root, record, replace=previous
            )

        if record.receipt_store is None:
            raise session_registry.SessionRegistryError("computer_session_indeterminate")
        key = create_receipt_key(record.request_id, shape=COMPUTER_SHAPE)
        if (
            await _claim_state(store, key, expected_identity=record.receipt_store, target=request)
            == "pending"
        ):
            raise session_registry.SessionRegistryError("computer_session_indeterminate")

        try:
            response = await create_desktop_session(
                _create_body(record),
                request,
                shape=COMPUTER_SHAPE,
                receipt_identity=record.receipt_store,
            )
        except BaseException as error:
            await _after_create_failure(root, store, record, error, target=request)
            raise

        payload = response.result
        if not isinstance(payload, dict):
            raise session_registry.SessionRegistryError("computer_session_owner_unknown")
        session_id = payload.get("session_id")
        replayed = payload.get("replayed", False)
        if not isinstance(session_id, str) or type(replayed) is not bool:
            raise session_registry.SessionRegistryError("computer_session_owner_unknown")

        # Publish and read back the dedicated shape after either a real create
        # or a finished-receipt replay, BEFORE the id becomes durable/usable.
        migrated = await run_interactive(
            request, _ensure_computer_shape, root, session_id, repair=True
        )
        if migrated:
            _notify_origin_migrated(request, pool, session_id)
        # Persist only the id returned by the real create (including its finished
        # receipt replay), then independently prove marker + pool servability.
        updated = replace(record, session_id=session_id)
        await run_interactive(request, session_registry.write_record, root, updated, replace=record)
        record = updated
        if record.session_id is None:
            raise session_registry.SessionRegistryError("computer_session_owner_unknown")
        state = await run_interactive(
            request,
            session_registry.classify_session,
            root,
            record.session_id,
            pool.session_id_servable,
            expected_shape=COMPUTER_SHAPE,
        )
        if state == "valid":
            return _session_answer(
                root,
                body.binding,
                record,
                record.session_id,
                created=not replayed,
                replayed=replayed,
            )
        # A definitively deleted id may be replaced once; the next loop iteration
        # mints a fresh generation.  Corruption never reaches this branch.


def _probe_computer_session_sync(
    root: Path,
    binding: str,
    servable_fn: Callable[[str], bool] | None,
) -> tuple[session_registry.SessionRecord | None, str | None]:
    """Single-thread-hop read-only probe for ``create=false`` hotkey ensure."""
    record = session_registry.read_record(root, binding)
    if record is None:
        return None, None
    if record.session_id is None:
        raise session_registry.SessionRegistryError("computer_session_indeterminate")
    if servable_fn is None:
        return record, None
    _ensure_computer_shape(root, record.session_id, repair=False)
    state = session_registry.classify_session(
        root,
        record.session_id,
        servable_fn,
        expected_shape=COMPUTER_SHAPE,
    )
    return record, state


def _validate_existing_probe_sync(
    root: Path,
    session_id: str,
    servable_fn: Callable[[str], bool],
) -> str:
    """Validate computer shape and servability in one thread hop."""
    _ensure_computer_shape(root, session_id, repair=False)
    return session_registry.classify_session(
        root,
        session_id,
        servable_fn,
        expected_shape=COMPUTER_SHAPE,
    )


def _pooled_computer_host_client(request: Request, root: Path) -> ComputerHostClient:
    """Reuse one persistent ``ComputerHostClient`` on ``app.state`` per root."""
    existing = getattr(request.app.state, "computer_host_client", None)
    if isinstance(existing, ComputerHostClient) and existing.root == root:
        return existing
    client = ComputerHostClient(root)
    request.app.state.computer_host_client = client
    return client


@router.post(
    "/v1/desktop/computer/session",
    response_model=CRUDResponse[ComputerSessionResult],
)
async def ensure_computer_session(
    body: ComputerSessionBody, request: Request
) -> CRUDResponse[ComputerSessionResult]:
    """Probe or get-or-create one local session without duplicate conversations.

    ``created`` is true only when THIS call executed a non-replayed create.
    ``replayed`` is true only for an ordinary create-receipt replay; valid record
    reuse and null probes leave both flags false.  ``root_key`` is only a cache
    namespace, never an authorization credential.  A deleted-record probe keeps
    its old revision so the UI can revoke that cache entry, but writes nothing;
    the later create generates a fresh revision and request id.
    """

    try:
        root = _config_root(request)
        if not body.create:
            # No pool, lock, receipt store, directory, or record is created on
            # a null probe. When DesktopSessions is already initialized, coalesce
            # record read + shape check + servability into ONE worker thread hop
            # and reuse its cached root_key for <5ms warm hotkey probes.
            existing_pool = getattr(request.app.state, "desktop_sessions", None)
            if isinstance(existing_pool, DesktopSessions):
                if session_registry.canonical_root(
                    existing_pool.root
                ) != session_registry.canonical_root(root):
                    raise session_registry.SessionRegistryError("computer_session_owner_unknown")
                _, pool_root_key = existing_pool.cached_root_key()
                record, state = await run_interactive(
                    request,
                    _probe_computer_session_sync,
                    root,
                    body.binding,
                    existing_pool.session_id_servable,
                )
                if record is None:
                    return _session_answer(
                        root, body.binding, None, None, cached_root_key=pool_root_key
                    )
                return _session_answer(
                    root,
                    body.binding,
                    record,
                    record.session_id if state == "valid" else None,
                    cached_root_key=pool_root_key,
                )
            record, _ = await run_interactive(
                request, _probe_computer_session_sync, root, body.binding, None
            )
            if record is None:
                return _session_answer(root, body.binding, None, None)
            assert record.session_id is not None
            pool = _pool_for(root, request)
            state = await run_interactive(
                request,
                _validate_existing_probe_sync,
                root,
                record.session_id,
                pool.session_id_servable,
            )
            return _session_answer(
                root,
                body.binding,
                record,
                record.session_id if state == "valid" else None,
            )

        pool = _pool_for(root, request)
        store = _receipts_for(root, request)
        lock = session_registry.make_lock(root, body.binding)
        try:
            await run_interactive(request, lock.acquire)
        except WakeLockBusy:
            raise session_registry.SessionRegistryError(
                "computer_session_lock_busy", status=503, retryable=True
            ) from None
        except (WakeLockUnavailable, OSError):
            raise session_registry.SessionRegistryError(
                "computer_session_lock_unavailable", status=503, retryable=True
            ) from None
        try:
            await run_interactive(request, session_registry.assert_lock_held, lock)
            return await _ensure_locked(body, request, root, pool, store)
        finally:
            # The lock file is durable and intentionally never unlinked, including
            # after contention or a failed create; unlinking would split waiters.
            await run_interactive(request, lock.release)
    except session_registry.SessionRegistryError as error:
        raise _session_http_error(error) from None
    except ReceiptStoreIdentityError:
        raise _session_http_error(
            session_registry.SessionRegistryError("computer_session_indeterminate")
        ) from None
    except ReceiptStoreSafetyError:
        raise _session_http_error(
            session_registry.SessionRegistryError(
                "computer_session_receipt_unsafe", status=409, retryable=False
            )
        ) from None


@router.post(
    "/v1/desktop/computer/session/resident",
    response_model=CRUDResponse[ComputerResidentResult],
)
async def pin_computer_resident_session(
    body: ComputerResidentBody, request: Request
) -> CRUDResponse[ComputerResidentResult]:
    """Ensure the dedicated Computer session AND pin it resident for ``lease_ttl_s``."""
    try:
        root = _config_root(request)
        pool = _pool_for(root, request)
        store = _receipts_for(root, request)
        lock = session_registry.make_lock(root, body.binding)
        try:
            await run_interactive(request, lock.acquire)
        except WakeLockBusy:
            raise session_registry.SessionRegistryError(
                "computer_session_lock_busy", status=503, retryable=True
            ) from None
        except (WakeLockUnavailable, OSError):
            raise session_registry.SessionRegistryError(
                "computer_session_lock_unavailable", status=503, retryable=True
            ) from None
        try:
            await run_interactive(request, session_registry.assert_lock_held, lock)
            ensured = await _ensure_locked(
                ComputerSessionBody(
                    binding=body.binding,
                    create=True,
                    cwd=body.cwd,
                    model=body.model,
                ),
                request,
                root,
                pool,
                store,
            )
        finally:
            await run_interactive(request, lock.release)

        base = ensured.result
        if base is None or base.session_id is None:
            raise session_registry.SessionRegistryError("computer_session_owner_unknown")
        pin_info = await pool.pin_resident(
            body.binding,
            base.session_id,
            ttl_s=body.lease_ttl_s,
        )
        return desktop_reply(
            ComputerResidentResult(
                session_id=base.session_id,
                binding=base.binding,
                root_key=base.root_key,
                revision=base.revision,
                created=base.created,
                replayed=base.replayed,
                resident=True,
                warm_state=pin_info["warm_state"],
                lease_ttl_s=pin_info["lease_ttl_s"],
                lease_expires_at=pin_info["lease_expires_at"],
                lease_expires_at_ms=pin_info["lease_expires_at_ms"],
            )
        )
    except DaemonRetiring:
        raise _session_http_error(
            session_registry.SessionRegistryError(
                "desktop_daemon_retiring", status=503, retryable=True
            )
        ) from None
    except KeyError:
        raise _session_http_error(
            session_registry.SessionRegistryError(
                "computer_session_not_found", status=404, retryable=False
            )
        ) from None
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "invalid_resident_pin_request",
                "message": str(error),
                "retryable": False,
            },
        ) from None
    except session_registry.SessionRegistryError as error:
        raise _session_http_error(error) from None
    except ReceiptStoreIdentityError:
        raise _session_http_error(
            session_registry.SessionRegistryError("computer_session_indeterminate")
        ) from None
    except ReceiptStoreSafetyError:
        raise _session_http_error(
            session_registry.SessionRegistryError(
                "computer_session_receipt_unsafe", status=409, retryable=False
            )
        ) from None


@router.delete(
    "/v1/desktop/computer/session/resident",
    response_model=CRUDResponse[ComputerResidentReleaseResult],
)
async def release_computer_resident_session(
    request: Request,
    binding: str = Query(
        default="default",
        min_length=1,
        max_length=64,
        pattern=session_registry.BINDING_PATTERN,
    ),
) -> CRUDResponse[ComputerResidentReleaseResult]:
    """Idempotently release a binding's resident Computer pin and withdraw its watch."""
    try:
        root = _config_root(request)
        existing_pool = getattr(request.app.state, "desktop_sessions", None)
        if not isinstance(existing_pool, DesktopSessions):
            return desktop_reply(
                ComputerResidentReleaseResult(released=False, binding=binding, session_id=None)
            )
        if session_registry.canonical_root(existing_pool.root) != session_registry.canonical_root(
            root
        ):
            raise session_registry.SessionRegistryError("computer_session_owner_unknown")
        outcome = await existing_pool.unpin_resident(binding)
        return desktop_reply(
            ComputerResidentReleaseResult(
                released=bool(outcome["released"]),
                binding=binding,
                session_id=outcome.get("session_id"),
            )
        )
    except session_registry.SessionRegistryError as error:
        raise _session_http_error(error) from None


def _resolve_companion_control_key(request: Request, root: Path) -> str | None:
    """Resolve the private companion direct-UI control key without logging it.

    Checks app state (injected by Desktop UI launcher/tests), the ``0600``
    ``run/computer-use/control.key`` file under ``config_dir``, and finally
    ``LOCAL_OPERATOR_COMPUTER_CONTROL_KEY``. Never exposed to ``agent_tool``.
    """
    state_key = getattr(request.app.state, "computer_control_key", None)
    if isinstance(state_key, str) and state_key.strip():
        return state_key.strip()
    key_path = root / "run" / "computer-use" / "control.key"
    if key_path.exists() and not is_link(key_path) and key_path.is_file():
        try:
            raw = key_path.read_text(encoding="utf-8").strip()
            if raw:
                return raw
        except OSError:
            pass
    env_key = os.environ.get("LOCAL_OPERATOR_COMPUTER_CONTROL_KEY", "").strip()
    return env_key or None


@router.post("/v1/desktop/computer/prewarm", response_model=CRUDResponse[dict[str, Any]])
async def prewarm_computer_context(
    request: Request,
    body: ComputerPrewarmBody | None = Body(default=None),
    session_id: str | None = Query(default=None),
    binding: str = Query(
        default="default",
        min_length=1,
        max_length=64,
        pattern=session_registry.BINDING_PATTERN,
    ),
    include_observation: bool = Query(default=True),
) -> CRUDResponse[dict[str, Any]]:
    """Non-blocking speech-onset prewarm of status, running apps, and warm screenshot cache."""
    # A separate facade cannot have a local Session if its engine was
    # never loaded. Importing it here used up the whole speech-onset window
    # before the hint could reach the actual owner.
    find_live_session = getattr(
        sys.modules.get("local_operator.session.session"), "find_live_session", None
    )

    root = _config_root(request)
    canonical_root = session_registry.canonical_root(root)
    body_session_id = (
        body.session_id.strip()
        if body is not None and isinstance(body.session_id, str) and body.session_id.strip()
        else None
    )
    query_session_id = (
        session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    )
    effective_session_id = body_session_id or query_session_id
    effective_binding = (
        body.binding if (body is not None and "binding" in body.model_fields_set) else binding
    )
    effective_include_obs = (
        body.include_observation
        if (body is not None and "include_observation" in body.model_fields_set)
        else include_observation
    )

    def _matches_root(sess: Any) -> bool:
        sess_cfg = getattr(sess, "_config_dir", None)
        if sess_cfg is None:
            return False
        try:
            return session_registry.canonical_root(Path(sess_cfg)) == canonical_root
        except OSError:
            return False

    target_session: Any = None
    resolved_session_id = effective_session_id

    if resolved_session_id is None:
        try:
            record = await run_interactive(
                request, session_registry.read_record, root, effective_binding
            )
        except Exception:  # noqa: BLE001 — speech-onset prewarm is strictly best-effort
            record = None
        if record is not None and record.session_id:
            resolved_session_id = record.session_id

    if resolved_session_id and callable(find_live_session):
        candidate = find_live_session(resolved_session_id)
        if candidate is not None and _matches_root(candidate):
            target_session = candidate
    if target_session is None:
        for ctrl in list_live_controllers(config_dir=root):
            if resolved_session_id is not None and ctrl.session_id != resolved_session_id:
                continue
            parent_fn = getattr(ctrl, "_parent_session", None)
            parent = parent_fn() if callable(parent_fn) else None
            if (
                parent is not None
                and _matches_root(parent)
                and callable(getattr(parent, "trigger_context_prewarm", None))
            ):
                target_session = parent
                resolved_session_id = getattr(parent, "session_id", None) or ctrl.session_id
                break

    prewarmed = False
    if target_session is not None:
        trigger = getattr(target_session, "trigger_context_prewarm", None)
        if callable(trigger):
            prewarmed = bool(trigger(force=True, include_observation=effective_include_obs))
        else:
            cache = getattr(target_session, "_desktop_context_cache", None)
            start_fn = getattr(cache, "start_prewarm", None) if cache is not None else None
            if callable(start_fn):
                prewarmed = (
                    start_fn(force=True, include_observation=effective_include_obs) is not None
                )

    elif resolved_session_id:
        # Only use an existing local attachment to the exact bound owner.
        # A hint must never acquire, dial, spawn, retry or take over a session.
        try:
            pool = _pool_for(root, request)
            bridge = await pool._resident_bridge(resolved_session_id)
            if bridge is not None and bridge.remote_row is None and bridge.remote is not None:
                prewarmed = await bridge.remote.prewarm_computer_context(
                    session_id=resolved_session_id, include_observation=effective_include_obs
                )
        except Exception:  # noqa: BLE001 — old owners and closing connections are a cache miss
            logger.debug("Computer prewarm unavailable on existing desktop attachment")

    return CRUDResponse[dict[str, Any]](
        status=200,
        message=(
            "Computer desktop context prewarm triggered"
            if prewarmed
            else "No active Computer session to prewarm"
        ),
        result={
            "prewarmed": prewarmed,
            "session_id": resolved_session_id,
        },
    )


@router.get("/v1/desktop/computer/status", response_model=CRUDResponse[dict[str, Any]])
async def get_computer_status(request: Request) -> CRUDResponse[dict[str, Any]]:
    """Strictly read-only status of the native Local Operator Computer host."""
    root = _config_root(request)
    liv, record = state_store.liveness(root)
    candidates = companion_path_candidates()
    staged_path = await run_interactive(request, discover_companion_path)
    staged_source = next(
        (candidate.source for candidate in candidates if candidate.path == staged_path),
        "staged",
    )
    staged_exists = await run_interactive(request, staged_path.exists)
    probe = (
        await run_interactive(request, verify_staged_companion, staged_path)
        if staged_exists
        else None
    )
    host_dict = record.model_dump(mode="json") if record is not None else None
    if isinstance(host_dict, dict):
        # Never leak the loopback bearer secret over Desktop API status.
        host_dict.pop("session_key", None)

    live_status: dict[str, Any] | None = None
    live_error: str | None = None
    if liv is not state_store.Liveness.ABSENT:
        client = _pooled_computer_host_client(request, root)
        try:
            live = await client.status(session_id="desktop-api-status", timeout_s=3.0)
            live_status = live.model_dump(mode="json")
        except (ComputerHostUnreachable, ComputerHostError) as exc:
            live_error = str(exc)

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer status retrieved",
        result={
            "liveness": liv.value,
            "host": host_dict,
            "staged": {
                "path": str(staged_path),
                "exists": staged_exists,
                "source": staged_source,
                "searched": [str(candidate.path) for candidate in candidates],
                "verified": probe.ok if probe is not None else False,
                "version": probe.version if probe is not None else "",
                "bundle_id": probe.bundle_id if probe is not None else "",
                "cdhash": probe.cdhash if probe is not None else None,
                "error": probe.error if (probe is not None and not probe.ok) else "",
            },
            "live_status": live_status,
            "live_error": live_error,
        },
    )


@router.get("/v1/desktop/computer/blocklist", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_blocklist(request: Request) -> CRUDResponse[dict[str, Any]]:
    """List user-blocked app IDs and the non-overridable companion self-protection ids."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        blocked = store.list_blocked_apps()
    except PolicyError as exc:
        raise HTTPException(
            status_code=500,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer block list retrieved",
        result={
            "blocked_apps": blocked,
            "count": len(blocked),
            # Non-overridable built-ins: the companion's own controls. OS
            # consent/security surfaces and credential apps are enforced by the
            # native engine, not by a Python list.
            "hard_denied_apps": sorted(COMPANION_OWN_APP_IDS),
            "hard_denied_prefixes": list(COMPANION_OWN_APP_PREFIXES),
        },
    )


@router.post("/v1/desktop/computer/blocklist", response_model=CRUDResponse[dict[str, Any]])
async def add_computer_blocklist_app(
    request: Request,
    body: BlockAppBody,
) -> CRUDResponse[dict[str, Any]]:
    """Add an app ID to the user-configured Computer block list via operator UI."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        # Preserve explicit V7 403 for voice attempts; enforce operator_ui on
        # this Desktop UI route so callers cannot spoof CLI/other authorities.
        normalized_authority = body.authority.strip().lower()
        if normalized_authority == "voice" or normalized_authority.startswith("voice"):
            raise VoicePolicyForbiddenError()
        if body.authority != "operator_ui":
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                "desktop blocklist route only accepts authority='operator_ui', "
                f"got {body.authority!r}",
            )
        blocked = store.block_app(body.app_id, authority="operator_ui")
        norm = normalize_app_id(body.app_id)
    except VoicePolicyForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "voice_policy_forbidden", "message": str(exc)},
        ) from exc
    except PolicyError as exc:
        status_code = 403 if exc.code == ErrorCode.HARD_DENIED_SURFACE else 400
        raise HTTPException(
            status_code=status_code,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Application added to Computer block list",
        result={
            "app_id": norm,
            "blocked_apps": blocked,
            "count": len(blocked),
        },
    )


@router.delete(
    "/v1/desktop/computer/blocklist/{app_id:path}",
    response_model=CRUDResponse[dict[str, Any]],
)
async def remove_computer_blocklist_app(
    request: Request,
    app_id: str,
    authority: str = Query(default="operator_ui"),
) -> CRUDResponse[dict[str, Any]]:
    """Remove an app ID from the user-configured Computer block list."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        # Preserve V7 403 parity with POST /v1/desktop/computer/blocklist.
        normalized_authority = authority.strip().lower()
        if normalized_authority == "voice" or normalized_authority.startswith("voice"):
            raise VoicePolicyForbiddenError()
        if authority != "operator_ui":
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                "desktop blocklist route only accepts authority='operator_ui', "
                f"got {authority!r}",
            )
        removed = store.unblock_app(app_id, authority="operator_ui")
        blocked = store.list_blocked_apps()
        norm = normalize_app_id(app_id)
    except VoicePolicyForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "voice_policy_forbidden", "message": str(exc)},
        ) from exc
    except PolicyError as exc:
        status_code = 403 if exc.code == ErrorCode.HARD_DENIED_SURFACE else 400
        raise HTTPException(
            status_code=status_code,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Application removed from Computer block list",
        result={
            "app_id": norm,
            "removed": removed,
            "blocked_apps": blocked,
            "count": len(blocked),
        },
    )


@router.get("/v1/desktop/computer/apps", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_apps(request: Request) -> CRUDResponse[dict[str, Any]]:
    """Strictly read-only query of live companion ``/apps`` (never launches)."""
    root = _config_root(request)
    liv, _record = state_store.liveness(root)
    if liv is state_store.Liveness.ABSENT:
        return CRUDResponse[dict[str, Any]](
            status=200,
            message="Computer companion is not running",
            result={"running": False, "apps": [], "error": None},
        )

    async with ComputerHostClient(root) as client:
        try:
            res = await client.apps(
                operation="list",
                session_id="desktop-api-apps",
                auto_start=False,
                timeout_s=3.0,
            )
            raw_apps = res.get("apps")
            apps = list(raw_apps) if isinstance(raw_apps, list) else []
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer apps retrieved",
                result={"running": True, "apps": apps, "error": None},
            )
        except ComputerHostUnreachable as exc:
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer companion unreachable",
                result={"running": False, "apps": [], "error": str(exc)},
            )
        except ComputerHostError as exc:
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer apps query failed",
                result={"running": True, "apps": [], "error": str(exc)},
            )


async def _run_os_permissions_guide(
    request: Request,
    root: Path,
    *,
    required_permissions: list[PermissionName] | None,
    session_id: str | None,
) -> dict[str, Any]:
    """Query live companion OS permissions and open Drag-to-Settings guide if missing."""
    requested_permissions: list[PermissionName] = list(
        dict.fromkeys(required_permissions or ["accessibility"])
    )
    permissions: dict[str, str] = {}
    liv, _record = state_store.liveness(root)
    companion_live = False
    guide_opened = False
    guide_permission: str | None = None
    call_session_id = (session_id or "").strip() or "desktop-api-permissions"

    if liv is not state_store.Liveness.ABSENT:
        async with ComputerHostClient(root) as client:
            try:
                live = await client.status(session_id=call_session_id, timeout_s=3.0)
                permissions = dict(live.permissions.model_dump(mode="json"))
                companion_live = True
            except (ComputerHostUnreachable, ComputerHostError) as exc:
                logger.warning("permissions/guide: companion /status failed: %s", exc)

            missing_permissions: list[PermissionName] = [
                perm for perm in requested_permissions if permissions.get(perm) != "granted"
            ]

            if companion_live and missing_permissions:
                first_missing = missing_permissions[0]
                control_key = _resolve_companion_control_key(request, root)
                try:
                    guide_res = await client.open_permissions_guide_direct(
                        permission=first_missing,
                        session_id=call_session_id,
                        control_key=control_key,
                        timeout_s=5.0,
                    )
                    guide_opened = bool(guide_res.get("opened", True))
                    guide_permission = first_missing if guide_opened else None
                except (ComputerHostUnreachable, ComputerHostError) as exc:
                    logger.warning(
                        "permissions/guide: companion /permissions/guide(%s) failed: %s",
                        first_missing,
                        exc,
                    )
    else:
        missing_permissions = list(requested_permissions)

    ready = companion_live and len(missing_permissions) == 0
    return {
        "missing_permissions": missing_permissions,
        "permissions": permissions,
        "guide_opened": guide_opened,
        "guide_permission": guide_permission,
        "ready": ready,
    }


@router.post(
    "/v1/desktop/computer/permissions/guide",
    response_model=CRUDResponse[dict[str, Any]],
)
async def guide_computer_permissions(
    request: Request,
    body: PermissionGuideBody,
) -> CRUDResponse[dict[str, Any]]:
    """Inspect live OS permissions and open the native Drag-to-Settings guide if missing."""
    root = _config_root(request)
    guide_result = await _run_os_permissions_guide(
        request,
        root,
        required_permissions=body.required_permissions,
        session_id=body.session_id,
    )
    ready = bool(guide_result["ready"])
    return CRUDResponse[dict[str, Any]](
        status=200,
        message=("Computer permissions ready" if ready else "OS permission onboarding required"),
        result=guide_result,
    )


@router.post(
    "/v1/desktop/computer/permissions/approve-and-guide",
    response_model=CRUDResponse[dict[str, Any]],
)
async def approve_and_guide_computer_permissions(
    request: Request,
    body: ApproveAndGuideBody,
) -> CRUDResponse[dict[str, Any]]:
    """Compatibility alias for OS permissions guidance only (no per-app approvals).

    Never stores or grants per-app approvals. If an optional ``app_id`` is
    supplied and identifies the companion's own controls, refuses with HTTP 403
    ``hard_denied_surface``. Otherwise checks live OS permissions and opens the
    native Drag-to-Settings guide for the first missing permission.
    """
    root = _config_root(request)
    resolved_app_id: str | None = None
    if body.app_id is not None:
        try:
            norm_app = validate_app_id(body.app_id)
        except PolicyError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": exc.code.value, "message": str(exc)},
            ) from exc
        if is_hard_denied_app(norm_app):
            raise HTTPException(
                status_code=403,
                detail={
                    "code": ErrorCode.HARD_DENIED_SURFACE.value,
                    "message": (
                        f"application {body.app_id!r} is Local Operator Computer's own "
                        "control surface and cannot be requested"
                    ),
                },
            )
        resolved_app_id = norm_app

    guide_result = await _run_os_permissions_guide(
        request,
        root,
        required_permissions=body.required_permissions,
        session_id=body.session_id,
    )
    ready = bool(guide_result["ready"])
    return CRUDResponse[dict[str, Any]](
        status=200,
        message=("Computer permissions ready" if ready else "OS permission onboarding required"),
        result={
            "approved": True,
            "app_id": resolved_app_id,
            **guide_result,
        },
    )


@router.get("/v1/desktop/computer/workers", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_workers(
    request: Request,
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """List live computer-use workers scoped to this daemon's config root."""
    root = _config_root(request)
    workers: list[dict[str, Any]] = []
    for controller in list_live_controllers(config_dir=root):
        if session_id is not None and controller.session_id != session_id:
            continue
        workers.extend(controller.list_workers())
    workers.sort(key=lambda row: float(row.get("started_at") or 0.0), reverse=True)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer workers retrieved",
        result={"workers": workers, "count": len(workers)},
    )


@router.get("/v1/desktop/computer/workers/{worker_id}", response_model=CRUDResponse[dict[str, Any]])
async def get_computer_worker(
    worker_id: str,
    request: Request,
    session_id: str | None = Query(default=None),
    from_step: int | None = Query(default=None, ge=0),
    to_step: int | None = Query(default=None, ge=0),
    tail: int | None = Query(default=None, ge=0, le=500),
    after_seq: int | None = Query(default=None, ge=0),
) -> CRUDResponse[dict[str, Any]]:
    """Inspect a live computer-use worker and query its redacted trajectory."""
    root = _config_root(request)
    found = find_live_worker(worker_id, session_id=session_id, config_dir=root)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    snap = controller.status(
        worker_id,
        from_step=from_step,
        to_step=to_step,
        tail=tail,
        after_seq=after_seq,
    )
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker retrieved",
        result=snap,
    )


@router.post(
    "/v1/desktop/computer/workers/{worker_id}/steer",
    response_model=CRUDResponse[dict[str, Any]],
)
async def steer_computer_worker(
    worker_id: str,
    body: WorkerSteerBody,
    request: Request,
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """Steer a running computer-use worker mid-flight."""
    root = _config_root(request)
    found = find_live_worker(worker_id, session_id=session_id, config_dir=root)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    try:
        snap = await controller.steer(
            worker_id,
            command=body.command,
            instruction=body.instruction,
            steer_id=body.steer_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_steer", "message": str(exc)},
        ) from exc
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker steered",
        result=snap,
    )


@router.post(
    "/v1/desktop/computer/workers/{worker_id}/stop",
    response_model=CRUDResponse[dict[str, Any]],
)
async def stop_computer_worker(
    worker_id: str,
    request: Request,
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """Cancel a computer-use worker and immediately release its desktop lease."""
    root = _config_root(request)
    found = find_live_worker(worker_id, session_id=session_id, config_dir=root)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    snap = await controller.stop(worker_id)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker stopped",
        result=snap,
    )


__all__ = ["router"]
