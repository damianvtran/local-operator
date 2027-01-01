"""Account-scoped Radient Cloud client against ``/v1/remote-compute/cloud``.

OWNER-TOKEN ONLY, NEVER A KEY CASCADE. Every call reuses the tunnels /
``RemoteComputeClient`` Radient OAuth ``aud=lop`` bearer flow
(``AuthStore.ensure_oauth_fresh_or_raise`` on the ``radient`` ``oauth`` row), never
an ambient inference API key or env key: cloud sessions are owned by, billed to
and visible to ONE Radient account, so a quota event may not switch accounts.

NO BODY OR BEARER IN ERRORS. Error bodies are read ONLY through the closed
``refusal_code`` / ``refusal_message`` readers in ``remote_compute.errors`` and
``httpx`` exceptions are never chained (an ``httpx`` error holds ``.request``,
which holds the ``Authorization`` header). SSE responses never expose
``Set-Cookie`` or any upstream header to callers.

NEVER FOLLOW A SERVER-SUPPLIED STREAM URL WITH A BEARER. Create responses carry
``stream_url`` as a convenience hint, but this client always constructs stream
and detail URLs from its own validated API origin + ``session_id`` so a hostile
or stale payload cannot redirect an OAuth bearer to another host.

SSE CONTRACT (RFC §5.1). Each connection starts with a ``snapshot`` frame
carrying ``epoch`` and ``version`` (1), followed by per-connection monotonic
``version`` deltas for that ``epoch``. ``StreamEpochTracker`` drops deltas from
old epochs and signals a gap when ``version != last_version + 1`` so the caller
reconnects for a fresh snapshot instead of applying an incomplete delta.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import enum
import json
import logging
import math
import urllib.parse
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import closing
from typing import Any

import httpx

from local_operator.async_http import tls_options
from local_operator.providers.auth_store import AuthStore
from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.remote_compute.client import (
    RemoteComputeClient,
    _decoded,
    _failed,
    check_idempotency_key,
    new_idempotency_key,
)
from local_operator.remote_compute.cloud_tiers import (
    ALLOWED_IDLE_TIMEOUT_SECONDS,
    CLOUD_COMPUTE_MODES,
    canonical_pool,
    is_valid_compute_mode,
)
from local_operator.remote_compute.config import is_loopback_host, resolve_api_url
from local_operator.remote_compute.errors import (
    InvalidRequest,
    RemoteComputeError,
    Unreachable,
    UnreadableEnvelope,
)
from local_operator.tunnels import api as tunnels_api
from local_operator.tunnels.errors import LoginRequired

logger = logging.getLogger(__name__)

#: All owner/client cloud routes mount under this prefix on the Radient API host.
CLOUD_BASE_PATH = "/v1/remote-compute/cloud"

#: Maximum UTF-8 byte length of one `steer` text (`§5` L278: <=32 KiB).
STEER_MAX_TEXT_BYTES = 32 * 1024

#: SLEEPING set from `§5` (`PATCH compute_mode` / `/wake` / steer wake rules).
CLOUD_SLEEPING_STATUSES: frozenset[str] = frozenset({"hibernated", "capacity_unavailable"})


class CloudSessionStatus(str, enum.Enum):
    """Exact `CloudSessionSummary.status` enum values from RFC §5."""

    PROVISIONING = "provisioning"
    RUNNING = "running"
    HIBERNATING = "hibernating"
    HIBERNATED = "hibernated"
    RECLAIMING = "reclaiming"
    CAPACITY_UNAVAILABLE = "capacity_unavailable"
    FAILED = "failed"
    DELETING = "deleting"


#: The exact set of `CloudSessionSummary.status` values as plain strings.
CLOUD_SESSION_STATUSES: frozenset[str] = frozenset(s.value for s in CloudSessionStatus)

#: Valid `restore_state` values reported by runner/server (§3.2 step 4, §7.4 3e).
CLOUD_RESTORE_STATES: frozenset[str] = frozenset({"fresh", "restored", "history_only"})


def _timestamp_epoch(value: object) -> float | None:
    """Convert an ISO-8601 string or numeric epoch (s or ms) to epoch seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            return None
        numeric = float(value)
        # Millisecond epochs from JS clients/servers are ~1.7e12 today.
        return numeric / 1000.0 if numeric >= 1e11 else numeric
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            stamp = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=datetime.timezone.utc)
        return stamp.timestamp()
    return None


def _session_path(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id.strip():
        raise InvalidRequest("A cloud session id is required.", code="invalid_request", status=400)
    return "/" + urllib.parse.quote(session_id, safe="")


def _validate_idle_timeout(value: int) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value not in ALLOWED_IDLE_TIMEOUT_SECONDS
    ):
        raise InvalidRequest(
            "idle_timeout_seconds is not an allowed value.",
            code="invalid_request",
            status=400,
        )


def _validate_base_url(raw: str) -> str:
    """Validate a bare API origin (https, or http on loopback for local tests)."""
    try:
        u = urllib.parse.urlsplit(raw)
        port = u.port  # raises ValueError on non-numeric or out-of-range ports
    except ValueError:
        raise InvalidApiOriginError() from None
    if (
        u.username is not None
        or u.password is not None
        or u.query != ""
        or u.fragment != ""
        or u.path not in ("", "/")
        or not u.hostname
        or any(ord(c) <= 32 or c in "%\\" for c in raw)
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise InvalidApiOriginError()
    if u.scheme == "http":
        if not is_loopback_host(u.hostname):
            raise InvalidApiOriginError()
    elif u.scheme != "https":
        raise InvalidApiOriginError()
    return f"{u.scheme}://{u.netloc}"


class InvalidApiOriginError(RemoteComputeError):
    """Base URL override is not a bare https origin (or loopback http for tests)."""

    def __init__(self) -> None:
        super().__init__(
            "Cloud API base URL must be a bare https origin (http only on loopback).",
            code="not_configured",
        )


def has_radient_login(credential_id: int | None = None) -> bool:
    """Whether this device holds a Radient OAuth login row (never raises)."""
    try:
        selected = credential_id if credential_id is not None else tunnels_api.credential_id(None)
        with closing(AuthStore()) as store:
            row = store.get_credential(selected)
            return row is not None and row.provider == "radient" and row.credential_type == "oauth"
    except Exception:  # noqa: BLE001 — absence of login is False, never a crash in UI gates
        return False


@dataclasses.dataclass(frozen=True)
class CloudSessionCost:
    """Live or billed cost block on `CloudSessionSummary` (§5)."""

    basis: str = "quote"
    amount_usd: str | float | None = None
    allowance_discount_usd: str | float | None = None
    uncollected_usd: str | float | None = None
    pool: str = ""

    @classmethod
    def from_dict(cls, value: object) -> "CloudSessionCost | None":
        if not isinstance(value, dict):
            return None
        return cls(
            basis=str(value.get("basis") or "quote"),
            amount_usd=value.get("amount_usd"),
            allowance_discount_usd=value.get("allowance_discount_usd"),
            uncollected_usd=value.get("uncollected_usd"),
            pool=canonical_pool(value.get("pool") if isinstance(value.get("pool"), str) else ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "amount_usd": self.amount_usd,
            "allowance_discount_usd": self.allowance_discount_usd,
            "uncollected_usd": self.uncollected_usd,
            "pool": self.pool,
        }


@dataclasses.dataclass(frozen=True)
class CloudSessionSummary:
    """Typed summary matching `CloudSessionSummary` in RFC §5 exactly."""

    session_id: str
    title: str
    compute_mode: str
    status: CloudSessionStatus
    observed_pool: str = ""
    restore_state: str = "fresh"
    created_at: str | None = None
    updated_at: str | None = None
    last_activity_at: str | None = None
    pinned: bool = False
    repo_label: str | None = None
    cost: CloudSessionCost | None = None
    model: str | None = None
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, value: object) -> "CloudSessionSummary":
        if not isinstance(value, dict):
            raise RemoteComputeError("Radient returned an invalid cloud session summary.")
        session_id = value.get("session_id")
        status_raw = value.get("status")
        if not isinstance(session_id, str) or not session_id:
            raise RemoteComputeError("Radient returned an invalid cloud session summary.")
        try:
            status = CloudSessionStatus(str(status_raw))
        except ValueError:
            raise RemoteComputeError("Radient returned an unknown cloud session status.") from None
        compute_mode = value.get("compute_mode")
        compute = compute_mode if isinstance(compute_mode, str) else ""
        restore = value.get("restore_state")
        restore_state = restore if isinstance(restore, str) and restore else "fresh"
        known = {
            "session_id",
            "title",
            "compute_mode",
            "observed_pool",
            "status",
            "restore_state",
            "created_at",
            "updated_at",
            "last_activity_at",
            "pinned",
            "repo_label",
            "cost",
            "model",
        }
        extra = {k: v for k, v in value.items() if k not in known}
        repo_label = value.get("repo_label")
        model = value.get("model")
        return cls(
            session_id=session_id,
            title=str(value.get("title") or ""),
            compute_mode=compute,
            status=status,
            observed_pool=canonical_pool(
                value.get("observed_pool") if isinstance(value.get("observed_pool"), str) else ""
            ),
            restore_state=restore_state,
            created_at=(
                value.get("created_at") if isinstance(value.get("created_at"), str) else None
            ),
            updated_at=(
                value.get("updated_at") if isinstance(value.get("updated_at"), str) else None
            ),
            last_activity_at=(
                value.get("last_activity_at")
                if isinstance(value.get("last_activity_at"), str)
                else None
            ),
            pinned=bool(value.get("pinned", False)),
            repo_label=repo_label if isinstance(repo_label, str) and repo_label else None,
            cost=CloudSessionCost.from_dict(value.get("cost")),
            model=model if isinstance(model, str) and model else None,
            extra=extra,
        )

    def activity_epoch(self) -> float:
        """Best epoch seconds for sidebar ordering (never 0 when timestamps exist)."""
        for candidate in (self.last_activity_at, self.updated_at, self.created_at):
            epoch = _timestamp_epoch(candidate)
            if epoch is not None:
                return epoch
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out.update(
            {
                "session_id": self.session_id,
                "title": self.title,
                "compute_mode": self.compute_mode,
                "observed_pool": self.observed_pool,
                "status": self.status.value,
                "restore_state": self.restore_state,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "last_activity_at": self.last_activity_at,
                "pinned": self.pinned,
                "repo_label": self.repo_label,
                "cost": self.cost.to_dict() if self.cost is not None else None,
                "model": self.model,
            }
        )
        return out


@dataclasses.dataclass(frozen=True)
class CloudSessionPage:
    sessions: list[CloudSessionSummary]
    next_cursor: str | None = None


@dataclasses.dataclass(frozen=True)
class CloudComputeModeInfo:
    id: str
    label_key: str = ""
    pool: str = ""
    ready: bool = False
    price_usd_per_hour: str | None = None
    upstream_usd_per_hour: str | None = None
    display_price: str | None = None
    idle_timeout_seconds: int = 0
    expected_start_seconds: int = 0

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "CloudComputeModeInfo":
        def _int(name: str) -> int:
            v = row.get(name)
            return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

        def _str(name: str) -> str | None:
            v = row.get(name)
            return v if isinstance(v, str) and v else None

        mode_id = str(row.get("id") or "")
        return cls(
            id=mode_id,
            label_key=str(row.get("label_key") or ""),
            pool=str(row.get("pool") or ""),
            ready=bool(row.get("ready", False)),
            price_usd_per_hour=_str("price_usd_per_hour"),
            upstream_usd_per_hour=_str("upstream_usd_per_hour"),
            display_price=_str("display_price"),
            idle_timeout_seconds=_int("idle_timeout_seconds"),
            expected_start_seconds=_int("expected_start_seconds"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label_key": self.label_key,
            "pool": self.pool,
            "ready": self.ready,
            "price_usd_per_hour": self.price_usd_per_hour,
            "upstream_usd_per_hour": self.upstream_usd_per_hour,
            "display_price": self.display_price,
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "expected_start_seconds": self.expected_start_seconds,
        }


@dataclasses.dataclass(frozen=True)
class CloudCapacity:
    """Typed `/cloud/capacity` answer (§5 row 1, §7.1 visibility rules)."""

    enabled: bool
    eligible: bool
    funded: bool
    offered: bool = True
    reason_code: str | None = None
    open_to_all: bool = False
    compute_modes: tuple[CloudComputeModeInfo, ...] = ()
    size: str = "m"
    free_hours: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    balance_usd: str | float | None = None
    raw: Mapping[str, Any] = dataclasses.field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, value: object) -> "CloudCapacity":
        if not isinstance(value, dict):
            raise RemoteComputeError("Radient returned an invalid cloud capacity answer.")
        rows = value.get("compute_modes")
        modes = (
            tuple(CloudComputeModeInfo.from_dict(r) for r in rows if isinstance(r, dict))
            if isinstance(rows, list)
            else ()
        )
        free = value.get("free_hours")
        reason = value.get("reason_code")
        # §7.1: server may report `offered: false` or `enabled: false` to hide the row.
        offered = bool(value.get("offered", True)) and bool(value.get("enabled", False))
        return cls(
            enabled=bool(value.get("enabled", False)),
            offered=offered,
            eligible=bool(value.get("eligible", False)),
            funded=bool(value.get("funded", False)),
            reason_code=reason if isinstance(reason, str) and reason else None,
            open_to_all=bool(value.get("open_to_all", False)),
            compute_modes=modes,
            size=str(value.get("size") or "m"),
            free_hours=dict(free) if isinstance(free, dict) else {},
            balance_usd=value.get("balance_usd"),
            raw=value,
        )

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.raw)
        out.update(
            {
                "enabled": self.enabled,
                "offered": self.offered,
                "eligible": self.eligible,
                "funded": self.funded,
                "reason_code": self.reason_code,
                "open_to_all": self.open_to_all,
                "compute_modes": [m.to_dict() for m in self.compute_modes],
                "size": self.size,
                "free_hours": dict(self.free_hours),
                "balance_usd": self.balance_usd,
            }
        )
        return out


@dataclasses.dataclass(frozen=True)
class CloudStreamEvent:
    """One parsed SSE frame from `/cloud/sessions/:sid/stream`."""

    event: str
    data: dict[str, Any]
    event_id: str | None = None


class CloudStreamGap(Exception):
    """A delta `version` gap (or epoch mismatch requiring resync) was observed."""


class StreamEpochTracker:
    """Apply §5.1 snapshot/delta ordering on one logical stream view.

    - `snapshot` resets ground truth to its `epoch` and `version`.
    - Deltas from an older `epoch` are ignored (return `"stale"`).
    - Deltas for the current `epoch` apply only when `version == last_version + 1`;
      otherwise raises `CloudStreamGap` so the caller reconnects for a snapshot.
    """

    def __init__(self) -> None:
        self.epoch: str | None = None
        self.last_version: int = 0

    def accept(self, event: CloudStreamEvent) -> str:
        etype = str(event.data.get("type") or event.event or "")
        if etype == "snapshot":
            epoch = event.data.get("epoch")
            if isinstance(epoch, str) and epoch:
                self.epoch = epoch
            elif isinstance(epoch, int) and not isinstance(epoch, bool):
                self.epoch = str(epoch)
            else:
                self.epoch = None
            v = event.data.get("version", 1)
            self.last_version = int(v) if isinstance(v, int) and not isinstance(v, bool) else 1
            return "snapshot"
        epoch = event.data.get("epoch")
        if self.epoch is not None and (
            (isinstance(epoch, str) and epoch and epoch != self.epoch)
            or (isinstance(epoch, int) and not isinstance(epoch, bool) and str(epoch) != self.epoch)
        ):
            return "stale"
        v = event.data.get("version")
        if isinstance(v, int) and not isinstance(v, bool):
            if v <= self.last_version:
                return "stale"
            if v != self.last_version + 1:
                raise CloudStreamGap(f"expected version {self.last_version + 1}, got {v}")
            self.last_version = v
        return "apply"


def _decode_sse_block(block_lines: list[str]) -> CloudStreamEvent | None:
    event_name = ""
    event_id: str | None = None
    data_lines: list[str] = []
    for line in block_lines:
        if not line or line.startswith(":"):
            continue
        field, sep, rest = line.partition(":")
        if sep and rest.startswith(" "):
            rest = rest[1:]
        if field == "event":
            event_name = rest
        elif field == "data":
            data_lines.append(rest)
        elif field == "id":
            event_id = rest
    if not data_lines:
        return None  # pure heartbeat comment or retry field: no event payload
    raw = "\n".join(data_lines)
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    data = parsed if isinstance(parsed, dict) else {"value": parsed}
    kind = event_name or (str(data.get("type")) if isinstance(data.get("type"), str) else "message")
    return CloudStreamEvent(event=kind, data=data, event_id=event_id)


def _cloud_failed(response: httpx.Response) -> RemoteComputeError | LoginRequired:
    """Typed refusal via `_failed` plus structured numeric `limit` / JSON `retry_after`.

    Only bounded numeric fields cross onto the exception — never server prose — so
    `{limit}` interpolation and `Retry-After` hints work without leaking body text.
    """
    err = _failed(response)
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        candidates = [
            body.get("limit"),
            body.get("max_active"),
            (
                (body.get("details") or {}).get("limit")
                if isinstance(body.get("details"), dict)
                else None
            ),
            (body.get("error") or {}).get("limit") if isinstance(body.get("error"), dict) else None,
        ]
        for c in candidates:
            if isinstance(c, int) and not isinstance(c, bool) and 0 < c < 1_000_000:
                setattr(err, "limit", c)
                break
        if getattr(err, "retry_after", None) is None:
            body_ra = body.get("retry_after")
            if isinstance(body_ra, (int, float)) and not isinstance(body_ra, bool) and body_ra >= 0:
                setattr(err, "retry_after", float(min(body_ra, 7200)))
    return err


class CloudComputeClient:
    """Async owner-scoped client for `/v1/remote-compute/cloud/*`.

    Pass an existing `httpx.AsyncClient` (BFF server lifetime) or omit to have the
    client own one closed by `aclose()` / `async with`.
    """

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        credential_id: int | None = None,
        expected_owner: str | None = None,
        base_url: str | None = None,
        login_guard: Callable[[], None] | None = None,
    ) -> None:
        self._login_guard = login_guard
        self._owns_client = client is None
        # Reuse the process-wide parsed TLS trust store (``bundled_ssl_context``)
        # so short-lived clients do not re-parse CA roots from disk on MainThread.
        self.client = client if client is not None else httpx.AsyncClient(**tls_options())
        self.selected = credential_id
        self.api_url = _validate_base_url(base_url if base_url is not None else resolve_api_url())
        # Delegate bearer acquisition to RemoteComputeClient so the OAuth store
        # lookup, refresh, and error taxonomy are one implementation.
        self._auth = RemoteComputeClient(
            self.client, credential_id=credential_id, expected_owner=expected_owner
        )
        self._auth.api_url = self.api_url

    async def __aenter__(self) -> "CloudComputeClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    def check_login(self) -> None:
        if self._login_guard is not None:
            self._login_guard()

    async def _headers(self) -> dict[str, str]:
        self.check_login()
        return await self._auth._headers()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float = 30.0,
    ) -> Any:
        headers = await self._headers()
        # OAuth refresh can suspend across a same-row re-login. Check after
        # acquiring headers, immediately before dispatch, not just at creation.
        self.check_login()
        if idempotency_key is not None:
            headers["Idempotency-Key"] = check_idempotency_key(idempotency_key)
        # Outside-handler raise so no httpx error (with Authorization header in
        # `.request`) survives on `__context__` or `__cause__`.
        response: httpx.Response | None = None
        try:
            response = await self.client.request(
                method,
                self.api_url + CLOUD_BASE_PATH + path,
                json=body if body is not None or method in ("POST", "PATCH") else None,
                params=params,
                headers=headers,
                timeout=timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            pass
        except (httpx.InvalidURL, UnicodeError):
            raise InvalidApiOriginError() from None
        self.check_login()
        if response is None:
            raise Unreachable("Radient could not be reached for this cloud request.")
        if response.status_code >= 400:
            raise _cloud_failed(response)
        if not response.is_success:
            # A redirect body cannot authorize a paid mutation, even when its
            # JSON happens to look like a valid capacity or session response.
            raise UnreadableEnvelope("cloud_response_status")
        if not response.content.strip():
            return {}
        return _decoded(response)

    # -- requests_v1: no cookie jar, redirects, retries or generic commands --

    async def _request_rpc(
        self,
        path: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        answer: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        # Construct the request directly, not via build_request: a long-lived
        # viewer must not replay cookies set on a previous owner response.
        content = None
        if body is not None:
            content = json.dumps(
                body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            if len(content) > wire.MAX_WRITE:
                raise wire.refusal(413)
        headers = {
            **await self._headers(),
            "Accept": "application/json",
            "Cache-Control": "no-store",
        }
        if content is not None:
            headers["Content-Type"] = "application/json"
        request = httpx.Request(
            "GET" if body is None else "POST",
            self.api_url + CLOUD_BASE_PATH + path,
            params=query,
            content=content,
            headers=headers,
        )
        self.check_login()
        status = 0
        data = bytearray()
        try:
            async with asyncio.timeout(15):
                response = await self.client.send(
                    request, stream=True, auth=None, follow_redirects=False
                )
                try:
                    status = response.status_code
                    limit = wire.MAX_READ if body is None and status == 200 else wire.MAX_ACK
                    async for chunk in response.aiter_bytes():
                        if len(data) + len(chunk) > limit:
                            data.clear()
                            break
                        data.extend(chunk)
                finally:
                    await response.aclose()
        except (httpx.HTTPError, TimeoutError):
            status = 0
        self.check_login()
        if status == 401:
            raise LoginRequired("radient_identity_changed")
        payload = None
        try:
            payload = wire.decode(bytes(data))
        except RemoteComputeError:
            pass
        if status in wire.REFUSALS:
            raise wire.refusal(status, (payload or {}).get("code"))
        if payload is None or status not in ((200, 202) if answer else (200,)):
            raise wire.refusal(504 if answer else 502)
        return status, payload

    async def list_requests(self, sid: str, *, cursor: str | None = None) -> dict[str, Any]:
        _, page = await self._request_rpc(
            f"/sessions/{wire.segment(sid)}/requests", query={"cursor": cursor} if cursor else None
        )
        wire.check_page(page, sid)
        return page

    async def get_request(
        self,
        sid: str,
        request_id: str,
        *,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        if attempt_id is not None:
            wire.check_attempt(attempt_id)
        _, detail = await self._request_rpc(
            f"/sessions/{wire.segment(sid)}/requests/{wire.segment(request_id)}",
            query={"attempt_id": attempt_id} if attempt_id else None,
        )
        wire.check_page(detail, sid, request_id=request_id, attempt_id=attempt_id)
        return detail

    async def request_challenge(
        self,
        sid: str,
        request_id: str,
        body: dict[str, Any],
        *,
        offer: wire.Offer,
    ) -> dict[str, Any]:
        offer.check(body, challenge=True)
        _, reply = await self._request_rpc(
            f"/sessions/{wire.segment(sid)}/requests/{wire.segment(request_id)}/challenge",
            body=body,
        )
        wire.check_challenge(reply, request_id, body, offer)
        return reply

    async def answer_request(
        self,
        sid: str,
        request_id: str,
        body: dict[str, Any],
        *,
        offer: wire.Offer,
    ) -> dict[str, Any]:
        offer.check(body, challenge=False)
        status, reply = await self._request_rpc(
            f"/sessions/{wire.segment(sid)}/requests/{wire.segment(request_id)}/answer",
            body=body,
            answer=True,
        )
        wire.check_receipt(reply, request_id, body["attempt_id"], body=body, status=status)
        return reply

    # -- read paths ---------------------------------------------------------

    async def capacity(self) -> CloudCapacity:
        payload = await self._request("GET", "/capacity")
        return CloudCapacity.from_dict(payload)

    async def offers_text_model(self, model: str) -> bool:
        """Check the live catalogue for this OAuth account, never a local cache."""
        reply = await self._auth._request("GET", "/v1/models")
        if reply.status != 200 or not isinstance(reply.payload, dict):
            return False
        rows = reply.payload.get("data")
        if not isinstance(rows, list):
            return False
        matches = [r for r in rows if isinstance(r, dict) and r.get("id") == model]
        if len(matches) != 1:
            return False
        arch = matches[0].get("architecture")
        return isinstance(arch, dict) and all(
            isinstance(arch.get(key), list) and "text" in arch[key]
            for key in ("input_modalities", "output_modalities")
        )

    async def list_sessions(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
        include_archived: bool = False,
    ) -> CloudSessionPage:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise InvalidRequest(
                "limit must be between 1 and 200.", code="invalid_request", status=400
            )
        params: dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        if include_archived:
            params["include_archived"] = "true"
        payload = await self._request("GET", "/sessions", params=params)
        rows = payload.get("sessions") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise UnreadableEnvelope("Radient returned a cloud session list without sessions.")
        summaries = [CloudSessionSummary.from_dict(row) for row in rows]
        next_cursor = payload.get("next_cursor") if isinstance(payload, dict) else None
        return CloudSessionPage(
            sessions=summaries,
            next_cursor=next_cursor if isinstance(next_cursor, str) and next_cursor else None,
        )

    async def get_session(self, session_id: str) -> dict[str, Any]:
        payload = await self._request("GET", f"/sessions{_session_path(session_id)}")
        if isinstance(payload, dict) and isinstance(payload.get("session"), dict):
            return payload["session"]
        if not isinstance(payload, dict):
            raise RemoteComputeError("Radient returned an invalid cloud session detail.")
        return payload

    async def get_summary(self, session_id: str) -> CloudSessionSummary:
        detail = await self.get_session(session_id)
        merged = {**detail, "session_id": detail.get("session_id") or session_id}
        return CloudSessionSummary.from_dict(merged)

    async def history(
        self,
        session_id: str,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        payload = await self._request(
            "GET", f"/sessions{_session_path(session_id)}/history", params=params
        )
        return payload if isinstance(payload, dict) else {}

    async def list_files(self, session_id: str) -> dict[str, Any]:
        payload = await self._request("GET", f"/sessions{_session_path(session_id)}/files")
        return payload if isinstance(payload, dict) else {}

    async def file_download_url(self, session_id: str, path: str) -> dict[str, Any]:
        if (
            not isinstance(path, str)
            or not path.strip()
            or path.startswith("/")
            or ".." in path.split("/")
        ):
            raise InvalidRequest(
                "path must be a relative workspace path.", code="invalid_request", status=400
            )
        payload = await self._request(
            "POST",
            f"/sessions{_session_path(session_id)}/files/download-url",
            body={"path": path},
        )
        return payload if isinstance(payload, dict) else {}

    async def upload_file(
        self,
        session_id: str,
        *,
        path: str | None = None,
        content_base64: str | None = None,
        data: bytes | None = None,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        """Upload one workspace file via canonical JSON `{path, content_base64}`.

        Cross-lane refusal addendum §3 binds P4 → P3 (and P3 → runner) to JSON so a
        single wire shape traverses every proxy without multipart re-encoding.
        """
        import base64 as _b64

        max_bytes = 25 * 1024 * 1024
        if content_base64 is None and data is not None:
            raw = bytes(data)
            if len(raw) > max_bytes:
                raise InvalidRequest("File exceeds 25 MB limit.", code="file_too_large", status=413)
            content_base64 = _b64.b64encode(raw).decode("ascii")
        if not isinstance(content_base64, str) or not content_base64:
            raise InvalidRequest(
                "content_base64 must be a non-empty base64 string.",
                code="invalid_request",
                status=400,
            )
        if len(content_base64) > (max_bytes * 4 // 3) + 16:
            raise InvalidRequest("File exceeds 25 MB limit.", code="file_too_large", status=413)
        try:
            decoded_len = len(_b64.b64decode(content_base64, validate=True))
        except (ValueError, TypeError):
            raise InvalidRequest(
                "content_base64 is not valid base64.", code="invalid_request", status=400
            ) from None
        if decoded_len > max_bytes:
            raise InvalidRequest("File exceeds 25 MB limit.", code="file_too_large", status=413)
        clean_path = path
        if not clean_path and filename:
            leaf = str(filename).replace("\\", "/").rsplit("/", 1)[-1].strip()
            if leaf and leaf not in (".", ".."):
                clean_path = f"uploads/{leaf}"
        body: dict[str, Any] = {"content_base64": content_base64}
        if clean_path:
            body["path"] = clean_path
        payload = await self._request(
            "POST",
            f"/sessions{_session_path(session_id)}/files/upload",
            body=body,
            timeout=60.0,
        )
        return payload if isinstance(payload, dict) else {}

    # -- write paths --------------------------------------------------------

    async def create_session(
        self,
        *,
        model: str | None = None,
        effort: str | None = None,
        compute_mode: str = "cheap",
        prompt: str | None = None,
        client_request_id: str | None = None,
        idempotency_key: str | None = None,
        images: list[Any] | None = None,
        repo_url: str | None = None,
        repo_sha: str | None = None,
        budget_usd: float | None = None,
        idle_timeout_seconds: int | None = None,
        allow_on_demand_fallback: bool | None = None,
    ) -> dict[str, Any]:
        if not is_valid_compute_mode(compute_mode):
            raise InvalidRequest(
                "compute_mode must be 'cheap' or 'fast'.", code="invalid_compute_mode", status=400
            )
        if images:
            raise InvalidRequest(
                "Image attachments are not supported on Radient Cloud.",
                code="cloud_images_unsupported",
                status=400,
            )
        body: dict[str, Any] = {
            "client_request_id": client_request_id or str(uuid.uuid4()),
            "compute_mode": compute_mode,
        }
        # Contract v1 §1: `model` optional on wire; P3 resolves "" / "default" to the
        # concrete cloud default model, so forward `"default"` or a real ID and omit None.
        if isinstance(model, str) and model.strip():
            body["model"] = model.strip()
        # The runner consumes session_config on first boot. Sending this only as a
        # later mutation races the first prompt, particularly on a prepared VM.
        if effort:
            body["effort"] = effort
        if prompt is not None and prompt != "":
            body["prompt"] = prompt
        if repo_url:
            body["repo_url"] = repo_url
        if repo_sha:
            body["repo_sha"] = repo_sha
        if budget_usd is not None:
            if isinstance(budget_usd, bool) or not isinstance(budget_usd, (int, float)):
                raise InvalidRequest(
                    "budget_usd must be a number.", code="invalid_request", status=400
                )
            if not math.isfinite(budget_usd) or budget_usd < 0:
                raise InvalidRequest("budget_usd must be >= 0.", code="invalid_request", status=400)
            body["budget_usd"] = budget_usd
        if idle_timeout_seconds is not None:
            _validate_idle_timeout(idle_timeout_seconds)
            body["idle_timeout_seconds"] = idle_timeout_seconds
        if allow_on_demand_fallback is not None:
            if not isinstance(allow_on_demand_fallback, bool):
                raise InvalidRequest(
                    "allow_on_demand_fallback must be a boolean.",
                    code="invalid_request",
                    status=400,
                )
            body["allow_on_demand_fallback"] = allow_on_demand_fallback
        key = check_idempotency_key(idempotency_key or new_idempotency_key())
        payload = await self._request("POST", "/sessions", body=body, idempotency_key=key)
        if not isinstance(payload, dict) or not isinstance(payload.get("session_id"), str):
            raise RemoteComputeError("Radient returned a cloud create response without session_id.")
        return payload

    async def prepare(
        self,
        *,
        compute_mode: str = "fast",
        client_request_id: str | None = None,
        model: str | None = None,
        accepted_price: str | None = None,
    ) -> dict[str, Any]:
        """Reuse the same body ID on retry: /prepare ignores Idempotency-Key."""
        if not is_valid_compute_mode(compute_mode):
            raise InvalidRequest(
                "compute_mode must be 'cheap' or 'fast'.", code="invalid_compute_mode", status=400
            )
        body: dict[str, Any] = {"compute_mode": compute_mode}
        # Keep omission for legacy callers. A paid CLI draft must instead name
        # the concrete model: the server coalesces drafts by owner, mode and model.
        if model is not None:
            if not isinstance(model, str) or not model.strip() or len(model) > 200:
                raise InvalidRequest("model", code="invalid_request", status=400)
            body["model"] = model
        if client_request_id:
            body["client_request_id"] = client_request_id
        if accepted_price is not None:
            if not client_request_id or not model or not accepted_price:
                raise InvalidRequest("accepted_prepare", code="invalid_request", status=400)
            body["accepted_prepare"] = {"version": 1, "price_usd_per_hour": accepted_price}
        payload = await self._request("POST", "/prepare", body=body)
        return payload if isinstance(payload, dict) else {}

    async def steer(
        self,
        session_id: str,
        text: str,
        *,
        request_id: str | None = None,
        images: list[Any] | None = None,
        prepared: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise InvalidRequest(
                "text must be a non-empty string.", code="invalid_request", status=400
            )
        if len(text.encode("utf-8")) > STEER_MAX_TEXT_BYTES:
            raise InvalidRequest("text exceeds 32 KiB.", code="invalid_request", status=400)
        if images:
            raise InvalidRequest(
                "Image attachments are not supported on Radient Cloud.",
                code="cloud_images_unsupported",
                status=400,
            )
        rid = request_id if request_id is not None else str(uuid.uuid4())
        try:
            uuid.UUID(str(rid))
        except ValueError:
            raise InvalidRequest(
                "request_id must be a UUID string.", code="invalid_request", status=400
            ) from None
        body: dict[str, Any] = {"text": text, "request_id": str(rid)}
        if prepared is not None:
            # Never turn a guarded first send into an ordinary (wake-capable)
            # steer. Older servers refuse unknown fields; do not retry without it.
            if not request_id or not prepared:
                raise InvalidRequest("prepared", code="invalid_request", status=400)
            body["prepared"] = dict(prepared)
        payload = await self._request(
            "POST", f"/sessions{_session_path(session_id)}/steer", body=body, timeout=30.0
        )
        return payload if isinstance(payload, dict) else {}

    async def wake(self, session_id: str) -> dict[str, Any]:
        payload = await self._request(
            "POST", f"/sessions{_session_path(session_id)}/wake", body={}, timeout=30.0
        )
        return payload if isinstance(payload, dict) else {}

    async def stop(self, session_id: str, *, mode: str = "interrupt") -> dict[str, Any]:
        if mode not in ("interrupt", "hibernate"):
            raise InvalidRequest(
                "mode must be 'interrupt' or 'hibernate'.", code="invalid_request", status=400
            )
        payload = await self._request(
            "POST", f"/sessions{_session_path(session_id)}/stop", body={"mode": mode}, timeout=30.0
        )
        return payload if isinstance(payload, dict) else {}

    async def session_settings(self, session_id: str) -> dict[str, Any]:
        """Read the actual runner's catalogues, never a local team or login inventory."""
        payload = await self._request("GET", f"/sessions{_session_path(session_id)}/settings")
        if not isinstance(payload, dict):
            raise RemoteComputeError("invalid_request", code="invalid_request", status=502)
        # A fresh VM has only its ephemeral run token. The daemon's mobile picker
        # deliberately excludes environment-only credentials, so /api/models can
        # legitimately omit every Pass model. Fetch the owner's actual offers on
        # the same pinned API origin, never an ambient desktop provider catalogue.
        models = payload.get("models")
        if isinstance(models, list) and not any(
            isinstance(row, dict) and row.get("provider") == "radient" for row in models
        ):
            offered = await self._pass_model_choices()
            models.extend(offered)
            if not offered:
                payload["degraded"] = True
        return payload

    async def _pass_model_choices(self) -> list[dict[str, Any]]:
        """Only display and selection fields cross into the desktop picker."""
        headers = await self._headers()
        self.check_login()
        try:
            response = await self.client.get(
                self.api_url + "/v1/models", headers=headers, timeout=4.0, follow_redirects=False
            )
            if response.status_code != 200:
                return []
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return []
        rows = payload.get("data") if isinstance(payload, dict) else None
        choices: list[dict[str, Any]] = []
        for row in rows if isinstance(rows, list) else ():
            if not isinstance(row, dict):
                continue
            model_id = row.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            name = row.get("name") if isinstance(row.get("name"), str) else None
            choice: dict[str, Any] = {
                "provider": "radient",
                "model_id": model_id,
                "selector": f"radient/{model_id}",
                "label": name or model_id,
                "name": name or model_id,
                "connected": True,
                "aggregated": True,
            }
            reasoning = row.get("reasoning")
            efforts = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
            if isinstance(efforts, list) and all(isinstance(e, str) for e in efforts):
                choice["efforts"] = efforts
            choices.append(choice)
        return choices

    async def change_session_settings(
        self,
        session_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
        team: str | None = None,
        team_bundle: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Send one typed mutation. An explicit empty team detaches the active team."""
        body = {
            key: value
            for key, value in (
                ("provider", provider),
                ("model_id", model_id),
                ("effort", effort),
                ("team", team),
                ("team_bundle", team_bundle),
                ("request_id", request_id or str(uuid.uuid4())),
            )
            if value is not None
        }
        payload = await self._request(
            "PATCH", f"/sessions{_session_path(session_id)}/settings", body=body
        )
        if (
            not isinstance(payload, dict)
            or payload.get("ok") is not True
            or payload.get("request_id") != body["request_id"]
        ):
            raise RemoteComputeError("relay_not_ready", code="relay_not_ready", status=502)
        return {"ok": True, "request_id": body["request_id"]}

    async def patch_session(
        self,
        session_id: str,
        *,
        pinned: bool | None = None,
        title: str | None = None,
        compute_mode: str | None = None,
        idle_timeout_seconds: int | None = None,
        allow_on_demand_fallback: bool | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if pinned is not None:
            if not isinstance(pinned, bool):
                raise InvalidRequest(
                    "pinned must be a boolean.", code="invalid_request", status=400
                )
            body["pinned"] = pinned
        if title is not None:
            body["title"] = title
        if compute_mode is not None:
            if not is_valid_compute_mode(compute_mode):
                raise InvalidRequest(
                    "compute_mode must be 'cheap' or 'fast'.",
                    code="invalid_compute_mode",
                    status=400,
                )
            body["compute_mode"] = compute_mode
        if idle_timeout_seconds is not None:
            _validate_idle_timeout(idle_timeout_seconds)
            body["idle_timeout_seconds"] = idle_timeout_seconds
        if allow_on_demand_fallback is not None:
            if not isinstance(allow_on_demand_fallback, bool):
                raise InvalidRequest(
                    "allow_on_demand_fallback must be a boolean.",
                    code="invalid_request",
                    status=400,
                )
            body["allow_on_demand_fallback"] = allow_on_demand_fallback
        payload = await self._request(
            "PATCH", f"/sessions{_session_path(session_id)}", body=body, timeout=30.0
        )
        if isinstance(payload, dict) and isinstance(payload.get("session"), dict):
            return payload["session"]
        return payload if isinstance(payload, dict) else {}

    async def delete_session(self, session_id: str) -> dict[str, Any]:
        payload = await self._request(
            "DELETE", f"/sessions{_session_path(session_id)}", timeout=60.0
        )
        return payload if isinstance(payload, dict) else {}

    # -- credential leases (design §4.4, owner routes) -----------------------

    @staticmethod
    def _lease_disabled(exc: RemoteComputeError) -> RemoteComputeError:
        """Name the feature-off 404; leave ordinary not-found answers alone.

        Only a 404 carrying ``credential_lease_unavailable`` is the flag-off
        answer (the routes are gated on `RADIENT_CLOUD_CREDENTIAL_LEASE_ENABLED`).
        A 404 for an unknown or cross-account lease id keeps its not-found
        error, so a revoke never claims the whole feature is disabled.
        """
        if (
            getattr(exc, "status", None) == 404
            and getattr(exc, "code", None) == "credential_lease_unavailable"
        ):
            return RemoteComputeError(
                "credential leases are not enabled",
                code="credential_lease_unavailable",
                status=404,
            )
        return exc

    async def put_credential_lease(
        self,
        *,
        key: str,
        kind: str,
        material: dict[str, Any],
        ttl_seconds: int | None = None,
        label: str | None = None,
        generation: int | None = None,
        session_id: str | None = None,
        source: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or replace one lease by `key`; returns metadata (never material)."""
        body: dict[str, Any] = {"key": key, "kind": kind, "material": material}
        if label is not None:
            body["label"] = label
        if ttl_seconds is not None:
            body["ttl_seconds"] = ttl_seconds
        if generation is not None:
            body["generation"] = generation
        if session_id is not None:
            body["session_id"] = session_id
        if source is not None:
            body["source"] = source
        try:
            payload = await self._request("PUT", "/credential-leases", body=body, timeout=30.0)
        except RemoteComputeError as exc:
            if (
                getattr(exc, "status", None) == 409
                and getattr(exc, "code", None) == "custody_handback_required"
            ):
                # Server-side custody fence (BLOCKER 1): only this documented
                # code rewrites the remedy; other 409s (busy/concurrent update)
                # stay ordinary retryable conflicts.
                raise RemoteComputeError(
                    f"{key} is in Radient Cloud refresh custody; run "
                    f"`lop cloud credentials handback {key}` to adopt the rotated "
                    "material, then publish again.",
                    code="custody_handback_required",
                    status=409,
                ) from None
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def list_credential_leases(
        self, *, include_returned_custody: bool = False
    ) -> dict[str, Any]:
        """List this account's lease metadata and status.

        ``include_returned_custody`` is the expired-while-offline read (design
        §4.6.4): it asks the server for returned custody leases WITH their material
        inside its 7-day retention window, so the laptop can adopt the rotated
        token before purging the custody entry.
        """
        params = {"include": "returned_custody"} if include_returned_custody else None
        try:
            payload = await self._request("GET", "/credential-leases", params=params)
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def revoke_credential_lease(self, lease_id: str) -> dict[str, Any]:
        """Kill switch for one lease."""
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise InvalidRequest("A lease id is required.", code="invalid_request", status=400)
        path = f"/credential-leases/{urllib.parse.quote(lease_id, safe='')}/revoke"
        try:
            payload = await self._request("POST", path, body={}, timeout=30.0)
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def revoke_all_credential_leases(self) -> dict[str, Any]:
        """Account kill switch: revoke every lease of this account."""
        try:
            payload = await self._request("POST", "/credential-leases/revoke-all", body={})
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def credential_lease_bearer(self, lease_id: str) -> dict[str, Any]:
        """Owner device while its custody lease is active: a fresh access token.

        Single-refresher path (design §4.6.2): the lease service refreshes the
        credential under its row lock and returns the access token; the caller
        keeps it in process memory only and never logs it.
        """
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise InvalidRequest("A lease id is required.", code="invalid_request", status=400)
        path = f"/credential-leases/{urllib.parse.quote(lease_id.strip(), safe='')}/bearer"
        try:
            payload = await self._request("POST", path, body={}, timeout=30.0)
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def handback_credential_lease(self, lease_id: str) -> dict[str, Any]:
        """Return the current rotated material to the owner device and end custody.

        This is the ONE owner route that carries material (design §4.4): the
        caller must atomically rewrite its local row before resuming local
        refresh, and must never print or log the returned values.
        """
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise InvalidRequest("A lease id is required.", code="invalid_request", status=400)
        path = f"/credential-leases/{urllib.parse.quote(lease_id.strip(), safe='')}/handback"
        try:
            payload = await self._request("POST", path, body={}, timeout=30.0)
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    # -- credential definitions profile + laptop→cloud session seed (§4.8/§4.9) --

    async def put_credential_profile(self, *, profile: dict[str, Any]) -> dict[str, Any]:
        """Publish the references-only definitions profile (design §4.8).

        PUT /v1/remote-compute/cloud/credential-profile takes the profile object
        itself (strict decode: mcp/skills/agents only, no envelope) and returns
        the stored document with ``updated_at``. A dark lease service answers
        404 ``credential_lease_unavailable``, named here like the lease routes.
        """
        try:
            payload = await self._request("PUT", "/credential-profile", body=profile, timeout=30.0)
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def get_credential_profile(self) -> dict[str, Any]:
        """Read this account's published definitions profile (or the empty profile)."""
        try:
            payload = await self._request("GET", "/credential-profile")
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    async def seed_session(
        self,
        *,
        prior_daemon_session_id: str,
        session_sha256: str,
        session_size_bytes: int,
        copy_trigger: str,
        client_request_id: str | None = None,
        idempotency_key: str | None = None,
        title: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        compute_mode: str | None = None,
        budget_usd: float | None = None,
        idle_timeout_seconds: int | None = None,
        allow_on_demand_fallback: bool | None = None,
        copy_set: list[str] | None = None,
        wakes: list[dict[str, Any]] | None = None,
        monitors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a NEW cloud session in the seed-pending state (202).

        Returns ``{session_id, status, compute_mode, pool, stream_url, seed:
        {state, snapshot_id, upload_url, upload_expires_at}}``. The archive is
        PUT to ``seed.upload_url`` (presigned, no bearer header) and then
        confirmed with :meth:`complete_session_seed`.
        """
        if not (
            isinstance(copy_trigger, str) and copy_trigger in ("laptop_offline", "user_requested")
        ):
            raise InvalidRequest(
                "copy_trigger must be 'laptop_offline' or 'user_requested'.",
                code="invalid_request",
                status=400,
            )
        prior = str(prior_daemon_session_id or "").strip().lower()
        if len(prior) != 12 or any(ch not in "0123456789abcdef" for ch in prior):
            raise InvalidRequest(
                "prior_daemon_session_id must be 12 hex chars.", code="invalid_request", status=400
            )
        sha = str(session_sha256 or "").strip().lower()
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            raise InvalidRequest(
                "session_sha256 must be 64 hex chars.", code="invalid_request", status=400
            )
        if (
            isinstance(session_size_bytes, bool)
            or not isinstance(session_size_bytes, int)
            or not 0 < session_size_bytes <= 512 * 1024 * 1024
        ):
            raise InvalidRequest(
                "session_size_bytes is out of bounds.", code="invalid_request", status=400
            )
        if compute_mode is not None and not is_valid_compute_mode(compute_mode):
            raise InvalidRequest(
                "compute_mode must be 'cheap' or 'fast'.", code="invalid_compute_mode", status=400
            )
        key = check_idempotency_key(idempotency_key or new_idempotency_key())
        body: dict[str, Any] = {
            "client_request_id": client_request_id or key,
            "prior_daemon_session_id": prior,
            "session_sha256": sha,
            "session_size_bytes": session_size_bytes,
            "copy_trigger": copy_trigger,
        }
        if title:
            body["title"] = title
        if model:
            body["model"] = model
        if effort:
            body["effort"] = effort
        if compute_mode:
            body["compute_mode"] = compute_mode
        if budget_usd is not None:
            if isinstance(budget_usd, bool) or not isinstance(budget_usd, (int, float)):
                raise InvalidRequest(
                    "budget_usd must be a number.", code="invalid_request", status=400
                )
            if not math.isfinite(budget_usd) or budget_usd < 0:
                raise InvalidRequest("budget_usd must be >= 0.", code="invalid_request", status=400)
            body["budget_usd"] = budget_usd
        if idle_timeout_seconds is not None:
            _validate_idle_timeout(idle_timeout_seconds)
            body["idle_timeout_seconds"] = idle_timeout_seconds
        if allow_on_demand_fallback is not None:
            if not isinstance(allow_on_demand_fallback, bool):
                raise InvalidRequest(
                    "allow_on_demand_fallback must be a boolean.",
                    code="invalid_request",
                    status=400,
                )
            body["allow_on_demand_fallback"] = allow_on_demand_fallback
        if copy_set:
            body["copy_set"] = list(copy_set)
        if wakes:
            body["wakes"] = wakes
        if monitors:
            body["monitors"] = monitors
        try:
            payload = await self._request(
                "POST", "/sessions/seed", body=body, idempotency_key=key, timeout=30.0
            )
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("session_id"), str):
            raise RemoteComputeError("Radient returned a cloud seed response without session_id.")
        return payload

    async def complete_session_seed(
        self,
        session_id: str,
        *,
        snapshot_id: str,
        sha256: str,
        size_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Confirm the seeded archive upload; returns the session detail (200)."""
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise InvalidRequest("snapshot_id is required.", code="invalid_request", status=400)
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise InvalidRequest("sha256 must be 64 hex chars.", code="invalid_request", status=400)
        body: dict[str, Any] = {"snapshot_id": snapshot_id.strip(), "sha256": sha256}
        if size_bytes is not None:
            body["size_bytes"] = size_bytes
        try:
            payload = await self._request(
                "POST",
                f"/sessions{_session_path(session_id)}/seed/complete",
                body=body,
                timeout=60.0,
            )
        except RemoteComputeError as exc:
            raise self._lease_disabled(exc) from None
        return payload if isinstance(payload, dict) else {}

    # -- SSE stream ---------------------------------------------------------

    async def stream(
        self, session_id: str, *, cursor: str | None = None, runner_handoff: bool = False
    ) -> AsyncGenerator[CloudStreamEvent, None]:
        """Yield SSE frames from `/cloud/sessions/:sid/stream` (no cookie exposure)."""
        headers = await self._headers()
        self.check_login()
        headers["Accept"] = "text/event-stream"
        headers["Cache-Control"] = "no-cache"
        # Only the terminal's first attach can trade an immediate reopen for
        # the server retry. Desktop and cursor resumes never make that trade.
        if runner_handoff and not cursor:
            headers["X-Radient-Runner-Stream"] = "1"
        if cursor:
            headers["Last-Event-ID"] = cursor
        timeout = httpx.Timeout(connect=10.0, read=65.0, write=30.0, pool=10.0)
        url = self.api_url + CLOUD_BASE_PATH + f"/sessions{_session_path(session_id)}/stream"

        # Keep `httpx` exceptions out of `__context__` on failure (bearer hygiene).
        # `read=65s` is an IDLE socket timeout (P3 sends `: heartbeat` every 15s),
        # never a 30s wall-clock cap on healthy streams.
        failure: BaseException | None = None
        try:
            params = {"cursor": cursor} if cursor else None
            async with self.client.stream(
                "GET", url, headers=headers, params=params, timeout=timeout, follow_redirects=False
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise _cloud_failed(response)
                block: list[str] = []
                async for raw_line in response.aiter_lines():
                    line = (
                        raw_line.decode("utf-8")
                        if isinstance(raw_line, (bytes, bytearray))
                        else raw_line
                    ).rstrip("\r")
                    if line == "":
                        event = _decode_sse_block(block)
                        block = []
                        if event is not None:
                            yield event
                    else:
                        block.append(line)
                event = _decode_sse_block(block)
                if event is not None:
                    yield event
        except GeneratorExit:
            raise
        except Exception as exc:  # noqa: BLE001 — normalize below without context chaining
            if isinstance(exc, (LoginRequired, RemoteComputeError)):
                failure = exc
            else:
                failure = Unreachable("Radient cloud event stream closed unexpectedly.")
        if failure is not None:
            raise failure from None


__all__ = [
    "CLOUD_BASE_PATH",
    "CLOUD_SESSION_STATUSES",
    "CLOUD_SLEEPING_STATUSES",
    "CLOUD_RESTORE_STATES",
    "CLOUD_COMPUTE_MODES",
    "STEER_MAX_TEXT_BYTES",
    "CloudCapacity",
    "CloudComputeClient",
    "CloudComputeModeInfo",
    "CloudSessionCost",
    "CloudSessionPage",
    "CloudSessionStatus",
    "CloudSessionSummary",
    "CloudStreamEvent",
    "CloudStreamGap",
    "StreamEpochTracker",
    "has_radient_login",
]
