"""Cloud session facade, canonical row projections and cached control-plane listing.

WHY A SEPARATE FACADE RATHER THAN MESH ``peer`` PLUMBING. Radient Cloud sessions
belong to the Radient account, never to a device or mesh network (RFC §7.2). A
cloud row carries ``id = "cloud:<session_id>"``, ``locality = "cloud"``,
``host_kind = "radient_cloud"`` and ``owner_device = ""`` so it never enters
mesh-only code paths (peer recall, tag drag, owner-device approval routing or
``locality == "remote"`` skips). It renders in the ordinary
Pinned / Running / Today / Yesterday sections with ``owner_device_name`` set to
``"Radient Cloud"`` and the existing 1-cell ``↗`` origin mark in the TUI.

ONE FACADE FOR TUI AND DESKTOP. ``CloudSessionFacade`` implements
``SessionProtocol`` (``session/protocol.py``) plus the ``AttachedSession`` read
surface (``history``, ``frontend_state``, ``subscribe``, ``prompt``, ``steer``,
``abort``, ``set_conversation_name``, ``set_model``). Opening a hibernated cloud
session reads its transcript mirror from ``agent-server`` Mongo (``GET
/cloud/sessions/:sid/history``) and NEVER wakes a VM; only ``prompt``/``steer``
(/steer) or an explicit ``wake`` starts compute.
"""

from __future__ import annotations

import asyncio
import atexit
import dataclasses
import datetime as dt
import hashlib
import inspect
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.harness.types import (
    AgentEndEvent,
    AgentMessage,
    AgentStartEvent,
    Message,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelSpec,
    TextContent,
    TurnEndEvent,
    TurnStartEvent,
)
from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_BRAND,
    CLOUD_HOST_KIND,
    CLOUD_ID_PREFIX,
    CLOUD_LOCALITY,
)
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.tunnels.errors import LoginRequired

if TYPE_CHECKING:
    # Type-only: `cloud_client` imports `httpx` at module scope, and `lop serve`
    # imports every router (and this facade) at boot. Runtime call sites import
    # the client types lazily so pure row projections stay HTTP-stack free.
    from local_operator.remote_compute.cloud_client import (
        CloudComputeClient,
        CloudSessionSummary,
    )
    from local_operator.session.frontend_state import (
        FrontendSessionState,
        FrontendSubscription,
    )

logger = logging.getLogger(__name__)

#: Server lifecycle buckets (`CloudSession.status` enum — RFC §5).
SLEEPING_CLOUD_STATUSES: frozenset[str] = frozenset({"hibernated", "capacity_unavailable"})
TERMINAL_CLOUD_STATUSES: frozenset[str] = frozenset({"deleting", "deleted", "failed"})
RUNNING_CLOUD_STATUSES: frozenset[str] = frozenset(
    {"provisioning", "running", "hibernating", "reclaiming"}
)

#: Per-refresh request budget, not a truncation limit on the account.
_CLOUD_LIST_MAX_PAGES = 5
#: Default join timeout (seconds) when stopping the reusable sync-bridge loop.
_SYNC_LOOP_STOP_JOIN_S = 5.0


def is_cloud_row_id(value: object) -> bool:
    """True iff ``value`` is a `cloud:<session_id>` canonical row id."""
    return (
        isinstance(value, str)
        and value.startswith(CLOUD_ID_PREFIX)
        and len(value) > len(CLOUD_ID_PREFIX)
    )


def cloud_row_id(cloud_session_id: str) -> str:
    """Return canonical `cloud:<session_id>` id (idempotent on prefixed input)."""
    raw = str(cloud_session_id or "").strip()
    if raw.startswith(CLOUD_ID_PREFIX):
        raw = raw[len(CLOUD_ID_PREFIX) :]
    if not raw:
        raise ValueError("cloud session_id must be non-empty")
    return f"{CLOUD_ID_PREFIX}{raw}"


def bare_cloud_session_id(session_id: str) -> str:
    """Extract bare server `session_id` from `cloud:<id>` or bare `<id>`.

    Raises typed `InvalidRequest` (HTTP 400) — never bare `ValueError` (500).
    """
    raw = str(session_id or "").strip()
    if raw.startswith(CLOUD_ID_PREFIX):
        raw = raw[len(CLOUD_ID_PREFIX) :]
    if not raw:
        from local_operator.remote_compute.errors import InvalidRequest

        raise InvalidRequest(
            "cloud session_id must be non-empty.", code="invalid_request", status=400
        )
    return raw


def _summary_dict(summary: CloudSessionSummary | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(summary, Mapping):
        return dict(summary)
    from local_operator.remote_compute.cloud_client import CloudSessionSummary

    if isinstance(summary, CloudSessionSummary):
        return summary.to_dict()
    return dict(summary)


def _status_value(value: Any) -> str:
    if value is None:
        return ""
    v = getattr(value, "value", value)
    return str(v)


def _parse_epoch(value: Any) -> float:
    """Parse ISO-8601 string or numeric epoch to float seconds (0.0 on miss)."""
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            return float(raw)
        except ValueError:
            pass
        try:
            d = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return 0.0
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    return 0.0


def cloud_summary_status(summary: CloudSessionSummary | Mapping[str, Any]) -> str:
    d = _summary_dict(summary)
    return _status_value(d.get("status"))


def cloud_summary_is_sleeping(summary: CloudSessionSummary | Mapping[str, Any]) -> bool:
    return cloud_summary_status(summary) in SLEEPING_CLOUD_STATUSES


def cloud_summary_to_session_row(summary: CloudSessionSummary | Mapping[str, Any]) -> Any:
    """Build a `resume.SessionRow` for TUI sidebar / `/resume` / remote_open."""
    from local_operator.resume import SessionRow

    d = _summary_dict(summary)
    sid = str(d.get("session_id") or "")
    row_id = cloud_row_id(sid)
    title = str(d.get("title") or "").strip() or CLOUD_BRAND
    status = _status_value(d.get("status"))
    created = _parse_epoch(d.get("created_at"))
    last_act = _parse_epoch(d.get("last_activity_at"))
    mtime = last_act or _parse_epoch(d.get("updated_at")) or created or time.time()
    repo_label = str(d.get("repo_label") or "").strip()
    return SessionRow(
        id=row_id,
        mtime=mtime,
        name=title,
        created_at=created or mtime,
        live_state=(
            "running"
            if status == "running"
            and (
                d.get("turn_running") is True
                or d.get("busy") is True
                or (d.get("turn_running") is None and d.get("busy") is None)
            )
            else ""
        ),
        kind="cloud",
        locality=CLOUD_LOCALITY,
        owner_device="",
        owner_device_name=f"{repo_label} · {CLOUD_BRAND}" if repo_label else CLOUD_BRAND,
        owner_network_name="",
        reachable=True,
        unreachable_reason="",
        placement_stale=False,
        last_user_at=last_act or None,
    )


def cloud_summary_to_desktop_row(
    summary: CloudSessionSummary | Mapping[str, Any],
) -> dict[str, Any]:
    """Build a validated `server.models.desktop_sessions.SessionRow` dict.

    `pinned` is always present with both booleans (server `CloudSession.pinned` is
    authoritative across devices per RFC §7.2 — local pin index never overrides).
    """
    from local_operator.server.models.desktop_sessions import (
        SessionRow as DesktopSessionRow,
    )

    d = _summary_dict(summary)
    sid = str(d.get("session_id") or "")
    row_id = cloud_row_id(sid)
    title = str(d.get("title") or "").strip() or CLOUD_BRAND
    status = _status_value(d.get("status"))
    created = _parse_epoch(d.get("created_at"))
    last_act = _parse_epoch(d.get("last_activity_at"))
    mtime = last_act or _parse_epoch(d.get("updated_at")) or created or time.time()
    cost = d.get("cost")
    cost_dict: dict[str, Any] | None
    if cost is not None and hasattr(cost, "to_dict"):
        cost_dict = cost.to_dict()
    elif isinstance(cost, Mapping):
        cost_dict = dict(cost)
    else:
        cost_dict = None
    payload: dict[str, Any] = {
        "id": row_id,
        "name": title,
        "mtime": mtime,
        "preview": "",
        "archived": False,
        "pinned": bool(d.get("pinned", False)),
        "tags": [],
        "locality": CLOUD_LOCALITY,
        "peer": None,
        "owner_device": "",
        "owner_device_name": CLOUD_BRAND,
        "reachable": True,
        "unreachable_reason": "",
        "origin": None,
        # Cloud discriminators read by desktop/TUI clients (additive).
        "host_kind": CLOUD_HOST_KIND,
        "cloud_session_id": sid,
        "compute_mode": str(d.get("compute_mode") or ""),
        "cloud_status": status,
        "turn_running": bool(d.get("turn_running", False)),
        "busy": bool(d.get("busy", False)),
        "restore_state": str(d.get("restore_state") or "fresh"),
        "observed_pool": str(d.get("observed_pool") or ""),
        "model": d.get("model"),
        "cost": cost_dict,
        "created_at": d.get("created_at"),
        "updated_at": d.get("updated_at"),
        "last_activity_at": d.get("last_activity_at"),
    }
    model = DesktopSessionRow(**payload)
    return model.model_dump(mode="json")


# -- Cached control-plane listing (never boots VMs, bounded cadence) ----------


@dataclasses.dataclass(frozen=True)
class CloudLogin:
    """Local selection only. Never retain credentials in the listing cache."""

    credential_id: int
    owner: str
    incarnation: str
    api_url: str

    def require_current(self) -> None:
        if self != cloud_login():
            raise LoginRequired("radient_identity_changed")

    def client(self) -> CloudComputeClient:
        from local_operator.remote_compute.cloud_client import CloudComputeClient

        return CloudComputeClient(
            credential_id=self.credential_id,
            expected_owner=self.owner,
            base_url=self.api_url,
            login_guard=self.require_current,
        )


def cloud_login() -> CloudLogin | None:
    """Read the live login even for cached hits; no refresh, network, or rotation."""
    from local_operator.providers.auth_store import AuthStore
    from local_operator.remote_compute.config import resolve_api_url

    try:
        api_url = resolve_api_url()
        with closing(AuthStore(read_only=True)) as store:
            binding = store.radient_login_binding(api_url + "/v1")
        return CloudLogin(*binding, api_url) if binding else None
    except Exception:  # noqa: BLE001 — an unreadable or legacy store is not authority
        return None


@dataclasses.dataclass
class _PageWalk:
    rows: dict[str, CloudSessionSummary] = dataclasses.field(default_factory=dict)
    cursor: str | None = None
    cursors: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class _Listing:
    scope: CloudLogin | Callable[[], CloudComputeClient]
    rows: dict[str, CloudSessionSummary] = dataclasses.field(default_factory=dict)
    walk: _PageWalk = dataclasses.field(default_factory=_PageWalk)
    checked_at: float = 0.0
    degraded: bool = False
    refresh: Future[None] | None = None


class CloudListingCache:
    """Process-local TTL cache for account `CloudSessionSummary` rows.

    TUI sidebar polls every ~2 s and desktop sidebar polls even faster; RFC §7.2
    bounds upstream listing to a ~5–10 s TTL cache (we use 8 s). Every refresh
    calls ONLY `GET /cloud/sessions` (Mongo read on the server — zero VMs boot).
    Failures surface as `degraded=["cloud_listing"]` while local results continue.
    """

    def __init__(self, *, ttl_s: float = 8.0) -> None:
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._listing: _Listing | None = None
        # Retain only opaque provenance across logout, never titles, account
        # names or bearer material. A stale renderer can outlive a login.
        self._observed: dict[bytes, tuple[bytes, float]] = {}
        self._sync_loop: asyncio.AbstractEventLoop | None = None
        self._sync_loop_thread: threading.Thread | None = None
        self._sync_loop_lock = threading.Lock()
        self._sync_loop_shelved: bool = False

    def _select_locked(
        self, factory: Callable[[], CloudComputeClient] | None = None
    ) -> _Listing | None:
        # One active account, never a map resurrecting an earlier login's rows.
        # Explicit client factories are separate authorities, not the default login.
        scope = factory if factory is not None else cloud_login()
        if scope is None:
            self._listing = None
        elif self._listing is None or self._listing.scope != scope:
            self._listing = _Listing(scope)
        return self._listing

    def _fresh(self, listing: _Listing) -> bool:
        return bool(listing.checked_at) and time.monotonic() - listing.checked_at < self.ttl_s

    def _read(self, expected: _Listing | None = None) -> tuple[list[CloudSessionSummary], bool]:
        with self._lock:
            if expected is not None and (
                self._listing is None or self._listing.scope != expected.scope
            ):
                return [], True
            # A pin may have replaced the walk while a picker was waiting.
            # Read the replacement, never a detached walk or another login.
            factory = expected.scope if expected and callable(expected.scope) else None
            listing = self._select_locked(factory)
            if expected is not None and (not listing or listing.scope != expected.scope):
                return [], True
            if listing is None:
                return [], False
            return list(listing.rows.values()), listing.degraded or not self._fresh(listing)

    def snapshot(self) -> tuple[list[CloudSessionSummary], bool]:
        return self._read()

    def selected_login(self) -> CloudLogin | None:
        with self._lock:
            listing = self._select_locked()
            if listing and isinstance(listing.scope, CloudLogin):
                return listing.scope
            return None

    def set_pinned(self, login: CloudLogin, bare: str, pinned: bool) -> None:
        with self._lock:
            listing = self._listing
            if not listing or listing.scope != login:
                return
            # Detach pre-PATCH requests, but keep the rest of this account's
            # catalogue visible until the next authoritative refresh.
            rows = listing.rows.copy()
            if bare in rows:
                rows[bare] = dataclasses.replace(rows[bare], pinned=pinned)
            self._listing = _Listing(login, rows=rows)

    @staticmethod
    def _fingerprint(value: str) -> bytes:
        return hashlib.sha256(value.encode()).digest()

    def _observe_locked(self, login: CloudLogin, ids: Sequence[str]) -> None:
        observation = (self._fingerprint(repr(login)), time.monotonic())
        for sid in ids:
            self._observed[self._fingerprint(sid)] = observation

    def observe(self, login: CloudLogin, ids: Sequence[str]) -> None:
        with self._lock:
            self._observe_locked(login, ids)

    def needs_owner_read(self, login: CloudLogin, sid: str) -> bool:
        """A fresh same-login server read avoids a redundant detail GET.

        This is not authorization: the server still authorizes every action.
        A different login must discover the session afresh, never inherit a
        retained tab. Unknown or expired evidence requires owner validation.
        """
        with self._lock:
            observation = self._observed.get(self._fingerprint(sid))
        if not observation:
            return True
        binding, observed_at = observation
        if binding != self._fingerprint(repr(login)):
            raise LoginRequired("radient_identity_changed")
        return time.monotonic() - observed_at >= self.ttl_s

    def invalidate(self, login: CloudLogin) -> None:
        # A late refusal or successful edit from A must not clear B's new cache.
        with self._lock:
            if self._listing and self._listing.scope == login:
                self._listing = None
            # Keep the crossover veto, but never reuse a refused login's freshness.
            binding = self._fingerprint(repr(login))
            for sid, (owner, _) in self._observed.items():
                if owner == binding:
                    self._observed[sid] = (binding, -self.ttl_s)

    def _begin(
        self, force: bool, factory: Callable[[], CloudComputeClient] | None
    ) -> _Listing | None:
        with self._lock:
            listing = self._select_locked(factory)
            if listing is None or (not force and self._fresh(listing)):
                return listing
            # A shared concurrent Future works across TUI, BFF and worker loops.
            if listing.refresh is None or listing.refresh.done():
                with self._sync_loop_lock:
                    loop = self._sync_loop_locked()
                    coro = self._refresh(listing)
                    try:
                        listing.refresh = asyncio.run_coroutine_threadsafe(coro, loop)
                    except BaseException:
                        coro.close()
                        raise
            return listing

    async def _refresh(self, listing: _Listing) -> None:
        scope = listing.scope
        walk = listing.walk
        failed = False
        try:
            await self._fetch_all(listing=listing)
        except Exception as exc:  # noqa: BLE001 — never fail local rows on an outage
            if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
                with self._lock:
                    if self._listing is listing:
                        self._listing = None
                raise
            logger.debug("cloud session listing unavailable: %s", type(exc).__name__)
            failed = True
        with self._lock:
            # Never publish a late reply, even if no other caller saw the switch.
            if self._listing is not listing:
                return
            if isinstance(scope, CloudLogin) and self._select_locked() is not listing:
                return
            if not failed and isinstance(scope, CloudLogin):
                self._observe_locked(scope, list(walk.rows))
            listing.degraded = failed or bool(walk.cursor)
            if listing.degraded:
                # The previous tail is still evidence until a complete walk.
                retained = {sid: row for sid, row in listing.rows.items() if sid not in walk.rows}
                listing.rows = walk.rows | retained
            else:
                listing.rows = walk.rows
            if failed or not walk.cursor:
                listing.walk = _PageWalk()
            listing.checked_at = time.monotonic()

    async def alist(
        self,
        *,
        force: bool = False,
        client_factory: Callable[[], CloudComputeClient] | None = None,
        query: str = "",
        limit: int | None = None,
    ) -> tuple[list[CloudSessionSummary], bool]:
        """Explicit Cloud reads may wait; cancellation must not cancel other readers."""
        listing = await asyncio.to_thread(self._begin, force, client_factory)
        if listing is None:
            raise LoginRequired("radient_identity_changed")
        if query.strip() and not force:
            # Search is a one-shot request. Keep matching same-login rows visible
            # during refresh; only a miss needs to await the shared HTTP read.
            rows, degraded = await asyncio.to_thread(self._read, listing)
            matches = self._filter(rows, query, limit)
            if matches:
                return matches, degraded
        if listing.refresh is not None:
            await asyncio.shield(asyncio.wrap_future(listing.refresh))
        rows, degraded = await asyncio.to_thread(self._read, listing)
        return self._filter(rows, query, limit), degraded

    def list_sync(
        self,
        *,
        force: bool = False,
        client_factory: Callable[[], CloudComputeClient] | None = None,
        query: str = "",
        limit: int | None = None,
    ) -> tuple[list[CloudSessionSummary], bool]:
        """Schedule cold/expired reads without holding up local sidebar or search rows."""
        try:
            listing = self._begin(force, client_factory)
            if listing is None:
                return [], False
            if force and listing.refresh is not None:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:  # Only an explicit worker read can wait.
                    listing.refresh.result()
            rows, degraded = self._read(listing)
            return self._filter(rows, query, limit), degraded
        except Exception:  # noqa: BLE001 — sync callers have no sign-in prompt
            return [], True

    def _sync_loop_locked(self) -> asyncio.AbstractEventLoop:
        """Return the cache's single background event loop, starting it lazily.

        CALLER MUST HOLD ``self._sync_loop_lock``. Reusing ONE long-lived
        daemon-thread event loop instead of calling ``asyncio.run(...)`` per
        sync refresh avoids allocating and discarding a fresh
        ``SelectorEventLoop`` cycle (with ``__del__`` finalizers) on every call.
        """
        if (
            self._sync_loop is None
            or self._sync_loop_shelved
            or self._sync_loop.is_closed()
            or self._sync_loop_thread is None
            or not self._sync_loop_thread.is_alive()
        ):
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=self._sync_loop_main,
                args=(loop,),
                name="cloud-listing-loop",
                daemon=True,
            )
            try:
                thread.start()
            except BaseException:
                loop.close()
                raise
            self._sync_loop = loop
            self._sync_loop_thread = thread
            self._sync_loop_shelved = False
        return self._sync_loop

    @staticmethod
    def _sync_loop_main(loop: asyncio.AbstractEventLoop) -> None:
        """Run the reusable sync-bridge loop and close it on its own thread.

        Mirrors ``RelayServer._page_loop_main``: ``loop.stop()`` only ends
        ``run_forever()``, leaving the selector, self-pipe, and default executor
        open until ``loop.close()``. Cancelling pending tasks and draining one
        ready-queue turn before closing avoids pending-task warnings and
        releases waiters immediately on teardown.
        """
        from local_operator.server.serve_qos import prioritize_worker_thread

        prioritize_worker_thread()
        asyncio.set_event_loop(loop)
        try:
            loop.run_forever()
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(asyncio.sleep(0))
                try:
                    loop.run_until_complete(
                        asyncio.wait_for(loop.shutdown_asyncgens(), timeout=1.0)
                    )
                except Exception:  # noqa: BLE001 — teardown must stay bounded and never raise
                    pass
                try:
                    loop.run_until_complete(
                        asyncio.wait_for(loop.shutdown_default_executor(), timeout=2.0)
                    )
                except Exception:  # noqa: BLE001 — teardown must stay bounded and never raise
                    pass
            finally:
                asyncio.set_event_loop(None)
                loop.close()

    def close(self, *, timeout: float = _SYNC_LOOP_STOP_JOIN_S) -> None:
        """Stop and join the reusable sync-bridge loop thread, releasing its FDs.

        Idempotent: safe to call when the loop was never started or already
        stopped. A subsequent :meth:`list_sync` call starts a fresh loop lazily.
        """
        with self._sync_loop_lock:
            loop = self._sync_loop
            thread = self._sync_loop_thread
            if loop is not None:
                if not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(loop.stop)
                    except RuntimeError:
                        # Loop closed concurrently between is_closed() and stop.
                        pass
                self._sync_loop = None
                self._sync_loop_shelved = True
        if thread is not None:
            if thread is not threading.current_thread():
                thread.join(timeout=timeout)
            if not thread.is_alive():
                with self._sync_loop_lock:
                    if self._sync_loop_thread is thread:
                        self._sync_loop_thread = None

    @staticmethod
    def _filter(
        rows: Sequence[CloudSessionSummary], query: str, limit: int | None
    ) -> list[CloudSessionSummary]:
        out = list(rows)
        q = (query or "").strip().casefold()
        if q:
            out = [
                r
                for r in out
                if q in (r.title or "").casefold()
                or q in r.session_id.casefold()
                or q == cloud_row_id(r.session_id).casefold()
                or q in (r.repo_label or "").casefold()
            ]
        return out if limit is None else out[: max(0, int(limit))]

    async def _fetch_all(self, *, listing: _Listing) -> None:
        scope, walk = listing.scope, listing.walk
        client = scope.client() if isinstance(scope, CloudLogin) else scope()
        try:
            # Continue beyond the old 500-row ceiling. Refresh the head even
            # during backfill: a session created on another device belongs on
            # the next poll, not after every older conversation has been read.
            resume = walk.cursor
            cursor: str | None = None
            for _ in range(_CLOUD_LIST_MAX_PAGES):
                # A logout, re-login or explicit invalidation can race any page.
                # Stop the old walk before spending another request on it.
                with self._lock:
                    if self._listing is not listing:
                        return
                    if isinstance(scope, CloudLogin) and self._select_locked() is not listing:
                        return
                page = await client.list_sessions(cursor=cursor, limit=100, include_archived=False)
                if cursor is None:
                    head = {s.session_id: s for s in page.sessions}
                    if not page.next_cursor:
                        walk.rows = head
                        walk.cursor = None
                        return
                    for sid, summary in walk.rows.items():
                        head.setdefault(sid, summary)
                    walk.rows = head
                    if resume:
                        cursor = resume
                        continue
                else:
                    for summary in page.sessions:
                        walk.rows.setdefault(summary.session_id, summary)
                cursor = page.next_cursor
                if not cursor:
                    walk.cursor = None
                    return
                if cursor in walk.cursors:
                    raise ValueError("repeated cloud listing cursor")
                walk.cursors.add(cursor)
                walk.cursor = cursor
        finally:
            await client.aclose()

    def find_sync(
        self,
        session_id: str,
        *,
        client_factory: Callable[[], CloudComputeClient] | None = None,
    ) -> CloudSessionSummary | None:
        """Find a summary by `cloud:<id>` or bare id, with at most one fresh read."""
        bare = bare_cloud_session_id(session_id)
        with self._lock:
            listing = self._select_locked(client_factory)
            if listing is None:
                return None
            if self._fresh(listing) and bare in listing.rows:
                return listing.rows[bare]
        # A worker can wait on an explicit lookup. A UI-loop caller still
        # gets an immediate placeholder and shares the background refresh.
        rows, _ = self.list_sync(force=True, client_factory=client_factory)
        return next((s for s in rows if s.session_id == bare), None)

    def find_cached(self, session_id: str) -> CloudSessionSummary | None:
        """Local-only cache lookup by `cloud:<id>` or bare id (ZERO network I/O).

        Used by `/resume <bare-id>` so an already-cached cloud session id opens its
        cloud viewer without an extra server round-trip or misrouting to local resume.
        """
        bare = bare_cloud_session_id(session_id)
        with self._lock:
            listing = self._select_locked()
            return listing.rows.get(bare) if listing else None


_CLOUD_CACHE = CloudListingCache()


def cloud_listing_cache() -> CloudListingCache:
    """The process-wide sidebar/open cloud listing cache."""
    return _CLOUD_CACHE


def reset_cloud_listing_cache_for_tests() -> None:
    global _CLOUD_CACHE
    old = _CLOUD_CACHE
    _CLOUD_CACHE = CloudListingCache()
    old.close()


def _close_cloud_listing_cache_at_exit() -> None:
    _CLOUD_CACHE.close(timeout=2.0)


atexit.register(_close_cloud_listing_cache_at_exit)


# -- Mirror history conversion -----------------------------------------------


def _text_from_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, Mapping):
                t = b.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "".join(parts)
    return ""


def _extract_history_items(payload: Any) -> list[Any]:
    """Extract raw mirror item list from the several server/mirror payload shapes.

    Order of preference per cross-lane contract v1 §3.1 and reviewer M3:
    `messages` -> `messages_tail` -> `entries`/`items`/`history` -> `events`
    (`event.data.messages` / `event.data.messages_tail` unwrapped).
    """
    if isinstance(payload, list):
        return list(payload)
    if not isinstance(payload, Mapping):
        return []
    proj = payload.get("projection") if isinstance(payload.get("projection"), Mapping) else None
    # Outer convenience arrays win when non-empty (contract §3.1/§3.2); otherwise
    # unwrap nested `projection.messages` / `projection.messages_tail`.
    for src in (payload, proj):
        if not isinstance(src, Mapping):
            continue
        for key in ("messages", "messages_tail"):
            v = src.get(key)
            if isinstance(v, list) and v:
                return list(v)
    for src in (payload, proj):
        if not isinstance(src, Mapping):
            continue
        tr_list = src.get("transcript")
        if isinstance(tr_list, list) and any(
            isinstance(x, Mapping) and ("role" in x or "text" in x or "content" in x)
            for x in tr_list
        ):
            return list(tr_list)
    for key in ("entries", "items", "history"):
        v = payload.get(key)
        if isinstance(v, list) and v:
            return list(v)
    # Nested `data` envelope (mirror frame or envelope)
    inner = payload.get("data")
    if isinstance(inner, Mapping):
        for key in ("messages", "messages_tail"):
            v = inner.get(key)
            if isinstance(v, list) and v:
                return list(v)
    for key in ("messages", "messages_tail"):
        v = payload.get(key)
        if isinstance(v, list):
            return list(v)
    events = payload.get("events")
    if isinstance(events, list):
        out: list[Any] = []
        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            ed = ev.get("data") if isinstance(ev.get("data"), Mapping) else ev
            sub = ed.get("messages") or ed.get("messages_tail") if isinstance(ed, Mapping) else None
            if isinstance(sub, list):
                out.extend(sub)
                continue
            etype = str(ev.get("type") or ev.get("event") or "").casefold()
            if any(tok in etype for tok in ("message", "entry", "turn")) and ("delta" not in etype):
                out.append(ed if isinstance(ed, Mapping) else ev)
        return out
    return []


def _stable_entry_id(it: Mapping[str, Any], role: str, text: str, created: Any) -> str:
    for k in ("id", "entry_id", "message_id", "uuid", "item_id"):
        v = it.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    seq = it.get("seq") or it.get("index") or it.get("ordinal")
    if isinstance(seq, int) and not isinstance(seq, bool):
        return f"m-seq-{seq}-{role}"
    digest = hashlib.sha256(
        f"{role}\x00{created or ''}\x00{text[:512]}".encode("utf-8")
    ).hexdigest()[:20]
    return f"m-{digest}"


def cloud_history_entries(payload: Any) -> list[dict[str, Any]]:
    """Normalize `/history` payload to stable `{id, role, text, content, created_at}` dicts.

    Dedupes by stable id (preserving first-seen order), maps roles onto
    `user|assistant|system|tool`, and tolerates `messages_tail` and `events` envelopes.
    """
    items = _extract_history_items(payload)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, Mapping):
            continue
        # Unwrap nested `message` object when present (daemon history frame shape).
        inner_m = it.get("message") if isinstance(it.get("message"), Mapping) else None
        src = inner_m if inner_m is not None else it
        role = str(src.get("role") or it.get("role") or "").lower()
        if role not in ("user", "assistant", "system", "tool"):
            t = str(it.get("type") or it.get("kind") or src.get("type") or "").casefold()
            if "user" in t:
                role = "user"
            elif "assistant" in t or "message" in t:
                role = "assistant"
            elif "system" in t:
                role = "system"
            elif "tool" in t:
                role = "tool"
            else:
                continue
        content_raw = src.get("content")
        text = (
            src.get("text")
            if isinstance(src.get("text"), str) and src.get("text")
            else _text_from_blocks(content_raw)
        )
        if not text and isinstance(src.get("content"), str):
            text = str(src.get("content"))
        if not text:
            continue
        blocks = (
            content_raw
            if isinstance(content_raw, list) and content_raw
            else [{"type": "text", "text": text}]
        )
        created = (
            src.get("created_at") or src.get("timestamp") or it.get("created_at") or it.get("ts")
        )
        eid = _stable_entry_id(it, role, text, created)
        if eid in seen:
            continue
        seen.add(eid)
        out.append(
            {
                "id": eid,
                "role": role,
                "text": text,
                "content": blocks,
                "created_at": created,
            }
        )
    return out


def cloud_history_page_meta(payload: Any) -> tuple[str | None, bool]:
    """Return `(next_cursor, has_more)` from a `/history` mirror response."""
    if not isinstance(payload, Mapping):
        return None, False
    nc = payload.get("next_cursor") or payload.get("cursor")
    next_cursor = str(nc) if isinstance(nc, str) and nc else None
    has_more = bool(payload.get("has_more", next_cursor is not None))
    return next_cursor, has_more


def cloud_entries_to_history_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map `cloud_history_entries` dicts to desktop canonical `HistoryEntry` dicts."""
    out: list[dict[str, Any]] = []
    for e in entries:
        ts_epoch = _parse_epoch(e.get("created_at")) or None
        content = e.get("content")
        blocks = (
            content
            if isinstance(content, list) and content
            else [{"type": "text", "text": e["text"]}]
        )
        payload = {
            "role": e["role"],
            "text": e["text"],
            "content": blocks,
            "message": {"role": e["role"], "content": blocks},
        }
        if e["role"] == "tool":
            payload["result"] = {"content": blocks, "is_error": False}
        out.append(
            {
                "id": str(e["id"]),
                "ts": ts_epoch,
                "type": "message",
                "payload": payload,
                "ts_source": "entry" if ts_epoch is not None else "unstated",
            }
        )
    return out


def cloud_history_to_messages(payload: Any) -> list[Message]:
    """Convert server `/history` mirror payload into deduped `Message` rows for TUI paint."""
    out: list[Message] = []
    for it in cloud_history_entries(payload):
        role = str(it["role"])
        text = str(it["text"])
        msg_kwargs: dict[str, Any] = {"role": role, "content": [TextContent(text=text)]}
        if role == "tool":
            tcid = f"cloud-tool-{it['id']}"
            msg_kwargs["tool_call_id"] = tcid
        try:
            out.append(Message(**msg_kwargs))
        except Exception:  # noqa: BLE001 — malformed mirror row never breaks open
            continue
    return out


# -- `CloudSessionFacade` (SessionProtocol + AttachedSession viewer surface) ---


def _request_page_key(page: dict[str, Any]) -> bytes:
    """Compare exact JSON semantics without retaining a second disclosure copy."""
    import json

    encoded = json.dumps(page, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).digest()


class CloudSessionFacade:
    """`SessionProtocol` implementation backed by `CloudComputeClient` `/cloud/*`.

    Concurrency model: `subscribe(handler)` starts ONE shared background SSE
    pump task on the running loop when the first handler attaches (or uses a
    bounded 2 s status/history poll when `/stream` is unavailable, e.g. hibernated
    state where stream is not proxied). Handlers receive real `AgentEvent`
    instances (`agent_start`, `message_start`/`turn_start`, `turn_end`, `agent_end`).
    `history()` returns the in-memory mirror synchronously (hydrated by
    `hydrate()` on open); it NEVER blocks on or wakes a cloud VM.
    """

    def __init__(
        self,
        cloud_session_id: str,
        *,
        client: CloudComputeClient | None = None,
        expected_login: CloudLogin | None = None,
        summary: CloudSessionSummary | Mapping[str, Any] | None = None,
        config_dir: Path | None = None,
        poll_interval_s: float = 2.0,
    ) -> None:
        from local_operator.remote_compute.cloud_client import CloudSessionSummary

        self.cloud_session_id = bare_cloud_session_id(cloud_session_id)
        self.session_id = cloud_row_id(self.cloud_session_id)
        self._client = client
        self._owns_client = client is None
        # A just-created SID and its provisional title belong to the login that
        # made the POST. Do not reselect a different account for hydration/SSE.
        self._login = expected_login or (cloud_login() if client is None else None)
        if summary is None:
            self._summary: CloudSessionSummary | None = None
        elif isinstance(summary, CloudSessionSummary):
            self._summary = summary
        else:
            self._summary = CloudSessionSummary.from_dict(dict(summary))
        self._config_dir = config_dir
        self._poll_interval_s = float(poll_interval_s)
        self._history: list[Message] = []
        self._history_entries: list[dict[str, Any]] = []
        self._last_event_cursor: str | None = None
        self._handlers: list[Callable[[Any], Any]] = []
        self._pump_task: asyncio.Task[Any] | None = None
        self._closed = False
        self._streaming = False
        self._queued: list[Message] = []
        self._approval_handler: Any = None
        self._ask_handler: Any = None
        self._name_holder: Any = None
        # Optional `SessionInteraction` compatibility hook read by `app.py`.
        self._viewer_displaying: bool = False
        from local_operator.server.utils.cloud_request_view import CloudRequestView

        self.cloud_requests = CloudRequestView(self.cloud_session_id)
        self._request_read: asyncio.Task[None] | None = None
        # Viewer-local only. A version change (including logout, disconnect
        # or a gesture) retires both in-flight and hydrated prefix evidence.
        self._request_prefix: tuple[int, bytes] | None = None

    # -- lifecycle / client ------------------------------------------------

    def _expire(self) -> None:
        """Drop the old login's material, including the host's shared title holder."""
        if self._closed:
            return
        self._closed = True
        self._handlers.clear()
        if self._request_read is not None and not self._request_read.done():
            loop = self._request_read.get_loop()
            if self._request_read is not asyncio.current_task(loop=loop):
                loop.call_soon_threadsafe(self._request_read.cancel)
        self._request_prefix = None
        self.cloud_requests.clear()
        self._history.clear()
        self._history_entries.clear()
        self._queued.clear()
        self._summary = None
        self._streaming = False
        self._last_event_cursor = None
        if self._name_holder is not None:
            self._name_holder.set("")
        if self._login is not None:
            cloud_listing_cache().invalidate(self._login)
        if self._pump_task is not None and not self._pump_task.done():
            loop = self._pump_task.get_loop()
            if self._pump_task is not asyncio.current_task(loop=loop):
                loop.call_soon_threadsafe(self._pump_task.cancel)
        if self._owns_client and self._client is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return  # dispose() still owns the client outside the UI loop.
            loop.create_task(self._client.aclose())
            self._client = None

    def _current(self) -> bool:
        if not self._closed and self._login is not None and self._login != cloud_login():
            self._expire()
        return not self._closed

    def _check_login(self) -> None:
        if not self._current() or (self._owns_client and self._login is None):
            raise LoginRequired("radient_identity_changed")

    async def _checked[T](self, operation: Awaitable[T]) -> T:
        # A transient failure is not permission to keep the old owner's state.
        try:
            return await operation
        except Exception as exc:
            if self._owns_client and (
                isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403)
            ):
                self._expire()
            raise
        finally:
            self._check_login()

    def _get_client(self) -> CloudComputeClient:
        self._check_login()
        if self._client is None:
            assert self._login is not None
            self._client = self._login.client()
        return self._client

    async def aclose(self) -> None:
        # A switch during the last adoption await can leave the host holding
        # this viewer. Expire its old title/history before dispose marks it closed.
        self._current()
        await self.dispose()

    async def dispose(self) -> None:
        """Detach viewer subscriptions and close owned client; never stops cloud VM."""
        self._closed = True
        self._handlers.clear()
        if self._request_read is not None and not self._request_read.done():
            loop = self._request_read.get_loop()
            if self._request_read is not asyncio.current_task(loop=loop):
                loop.call_soon_threadsafe(self._request_read.cancel)
        self._request_prefix = None
        self.cloud_requests.clear()
        if self._pump_task is not None:
            self._pump_task.cancel()
            try:
                await self._pump_task
            except (asyncio.CancelledError, Exception):
                pass
            self._pump_task = None
        if self._owns_client and self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                pass

    # -- protocol properties ----------------------------------------------

    @property
    def owns_runtime(self) -> bool:
        return False

    @property
    def outcome_is_synchronous(self) -> bool:
        return False

    @property
    def runtime_locality(self) -> str:
        # SessionProtocol RuntimeLocality: "another-machine" (cloud compute).
        return "another-machine"

    @property
    def agent_id(self) -> str:
        return self.cloud_session_id

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def summary(self) -> CloudSessionSummary | None:
        self._current()
        return self._summary

    @property
    def is_sleeping(self) -> bool:
        if self._summary is None:
            return False
        return cloud_summary_is_sleeping(self._summary.to_dict())

    @property
    def model(self) -> ModelSpec:
        # The summary's model IS the Radient Pass /v1/models id, and those ids carry
        # slashes of their own (deepseek/deepseek-v4-pro). Splitting on the first "/"
        # turned it into "deepseek-v4-pro" and a `/new cloud` typed in the adopted
        # session inherited that leaf (or radient/<leaf>), which the server stores
        # verbatim and every turn fails on a provider 500 (E2E-P6). The provider is
        # already "radient", so the id is kept whole. A value an older build wrote
        # with OUR namespace in front ("radient/<leaf>") is not a catalogue id and
        # degrades to the placeholder like any other unreadable summary, so a create
        # derived from it falls back to the server default instead of re-sending it.
        from local_operator.remote_compute.hosting import (
            CLOUD_MODEL_UNKNOWN,
            is_radient_namespaced,
            radient_model_id,
        )

        raw = ""
        if self._summary is not None and self._summary.model:
            raw = str(self._summary.model).strip()
        model_id = "" if is_radient_namespaced(raw) else radient_model_id(raw)
        return ModelSpec(
            provider="radient",
            model_id=model_id or CLOUD_MODEL_UNKNOWN,
            supports_images=False,
            supports_images_stated=True,
        )

    @property
    def effective_model(self) -> ModelSpec:
        return self.model

    @property
    def model_label(self) -> str:
        if self._summary is not None and self._summary.model:
            return str(self._summary.model)
        return CLOUD_BRAND

    @property
    def effective_model_label(self) -> str:
        return self.model_label

    @property
    def goal(self) -> str:
        return ""

    @property
    def conversation_name(self) -> str:
        self._current()
        return (self._summary.title if self._summary and self._summary.title else "") or ""

    @property
    def conversation_name_state(self) -> Any:
        from local_operator.session.naming import ConversationName

        self._current()
        holder = self._name_holder
        if holder is None:
            holder = ConversationName(text=self.conversation_name, user_set=False)
            self._name_holder = holder
        return holder

    @property
    def frontend_state(self) -> FrontendSessionState:
        self._current()
        return self.cloud_requests.store.state

    @property
    def frontend_state_reference(self) -> tuple[None, FrontendSessionState]:
        self._current()
        return None, self.cloud_requests.store.state_reference()

    def subscribe_frontend(self, handler: Callable[[Any], None]) -> FrontendSubscription:
        self._check_login()
        return self.cloud_requests.store.subscribe(handler)

    def _apply_request_prefix(self, page: dict[str, Any], prefix: bytes) -> bool:
        # GET and SSE may win this race in either order. Bind the exact page
        # (including cursor, offers and bindings) to the current viewer cut,
        # never just to a revision advertised by the producer.
        if self._request_prefix == (self.cloud_requests.version, prefix):
            return False
        self.cloud_requests.apply(page)
        self._request_prefix = self.cloud_requests.version, prefix
        return True

    async def refresh_requests(
        self, first: dict[str, Any] | None = None, *, expected_version: int | None = None
    ) -> None:
        """One no-wake read per attach/gap, not a poll per card or a wake."""
        version = self.cloud_requests.version
        if expected_version is not None and version != expected_version:
            return
        try:
            client = self._get_client()
            if not hasattr(client, "list_requests"):
                return
            page = (
                first
                if first is not None
                else await self._checked(client.list_requests(self.cloud_session_id))
            )
            if version != self.cloud_requests.version:
                return
            prefix = _request_page_key(page) if page.get("next_cursor") else None
            if prefix is not None:
                self._apply_request_prefix(page, prefix)
                version = self.cloud_requests.version
            seen: set[str] = set()
            while cursor := page.get("next_cursor"):
                if cursor in seen or version != self.cloud_requests.version:
                    return
                seen.add(cursor)
                part = await self._checked(
                    client.list_requests(self.cloud_session_id, cursor=cursor)
                )
                if self._request_prefix != (version, prefix) or any(
                    page[k] != part[k]
                    for k in (
                        "generation",
                        "set_revision",
                        "trust_revision",
                        "availability",
                        "capabilities",
                    )
                ):
                    return
                page = {**part, "items": [*page["items"], *part["items"]]}
            if version == self.cloud_requests.version:
                self.cloud_requests.apply(page)
                if prefix is not None and not self.cloud_requests.partial:
                    self._request_prefix = self.cloud_requests.version, prefix
        except (LoginRequired, ValueError):
            # Old servers have no GET /requests. Only their legacy projection
            # describes pending work, and it is always read-only.
            return

    def _refresh_requests_soon(
        self, first: dict[str, Any] | None = None, *, rebind: bool = False
    ) -> None:
        # A new runner or SSE prefix supersedes a concurrent initial GET.
        # Coalescing with that now-fenced read would strand the new view.
        if self._request_read is not None and not self._request_read.done():
            if first is None and not rebind:
                return
            self._request_read.cancel()
        self._request_read = asyncio.create_task(
            self.refresh_requests(first, expected_version=self.cloud_requests.version)
        )

    async def _answer_card(self, handle: str, action: str, data: dict[str, Any]) -> dict[str, Any]:
        from local_operator.tui.cloud_requests import request_outcome

        try:
            client = self._get_client()
            card = self.cloud_requests.find(handle)
            if not card:
                raise wire.refusal(409)
            rid = card.item["id"]
            body = card.body(action, data)
            self.cloud_requests.invalidate(card)
            try:
                receipt = await self._checked(
                    client.answer_request(self.cloud_session_id, rid, body, offer=card.offer)
                )
            except RemoteComputeError as exc:
                if exc.status != 504:
                    raise
                receipt = None
            if not receipt or receipt["status"] != "settled":
                # Only reconcile *this* attempt. Absence isn't success and a
                # dropped acknowledgement never permits a second submission.
                try:
                    detail = await self._checked(
                        client.get_request(
                            self.cloud_session_id, rid, attempt_id=body["attempt_id"]
                        )
                    )
                    receipt = detail.get("receipt")
                    wire.check_receipt(receipt, rid, body["attempt_id"], body=body, status=200)
                except RemoteComputeError:
                    raise wire.refusal(504) from None
            return request_outcome(receipt=receipt)
        except (RemoteComputeError, LoginRequired) as exc:
            return request_outcome(error=exc)
        finally:
            if not self._closed:
                self._refresh_requests_soon()

    async def respond_ask(
        self, ask_id: str, answers: dict[str, list[str]], *, by: str = "unknown"
    ) -> dict[str, Any]:
        # `by` exists for the local picker protocol only. No caller provenance
        # is serialized; the originating runtime records the actual assurance.
        from local_operator.tui.cloud_requests import picker_action, request_outcome

        self._current()
        card = self.cloud_requests.find(ask_id)
        if card is None:
            return request_outcome(error=wire.refusal(409))
        decision = picker_action(card, answers)
        if decision is None:
            return {"ok": True}
        return await self._answer_card(ask_id, *decision)

    async def revise_ask(
        self, ask_id: str, answers: dict[str, list[str]], *, by: str = "unknown"
    ) -> dict[str, Any]:
        return await self._answer_card(ask_id, "ask_revise", {"answers": answers})

    async def decline_ask(self, ask_id: str, *, by: str = "unknown") -> dict[str, Any]:
        return await self._answer_card(ask_id, "ask_decline", {})

    async def dismiss_ask(
        self, ask_id: str, *, by: str = "unknown", reason: str | None = None
    ) -> dict[str, Any]:
        return await self._answer_card(
            ask_id, "ask_dismiss", {} if reason is None else {"reason": reason}
        )

    # -- history / hydrate -------------------------------------------------

    def history(self) -> list[AgentMessage]:
        self._current()
        return list(self._history)

    async def hydrate(self) -> None:
        """Refresh summary + mirrored transcript from Mongo (never wakes VM, deduped by id)."""
        from local_operator.remote_compute.cloud_client import CloudSessionSummary

        client = self._get_client()
        try:
            detail = await self._checked(client.get_session(self.cloud_session_id))
            if isinstance(detail, Mapping):
                sdata = (
                    detail.get("session") if isinstance(detail.get("session"), Mapping) else detail
                )
                if isinstance(sdata, Mapping) and "session_id" in sdata:
                    self._summary = CloudSessionSummary.from_dict(dict(sdata))
        except Exception as exc:  # noqa: BLE001 — summary refresh best-effort unless auth failed
            if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
                raise
        payload = await self._checked(client.history(self.cloud_session_id, limit=200))
        # Only the initial history is replayed by the TUI. After subscription,
        # a resync can discover the reply before the next SSE frame does.
        self._apply_history_entries(
            self._history_page_entries(payload), notify=bool(self._handlers)
        )

    def _history_page_entries(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Keep the page's ordering and text, not a legacy synthetic assistant role.

        Older servers defaulted kind-only daemon rows to assistant in `messages`.
        The page also carries the original mirror rows. Join only by explicit ID
        in this session, never by position or text (a reply may echo a prompt).
        """
        entries = cloud_history_entries(payload)
        # A normalized-only poll must not undo a known prompt's attribution.
        roles = {e["id"]: e["role"] for e in self._history_entries if e["role"] != "assistant"}
        events = payload.get("events")
        for event in events if isinstance(events, list) else ():
            if (
                not isinstance(event, Mapping)
                or event.get("type", "mirror_delta") != "mirror_delta"
                or event.get("session_id", self.cloud_session_id) != self.cloud_session_id
            ):
                continue
            data = event.get("data")
            if not isinstance(data, Mapping):
                continue
            for key in ("messages_tail", "events"):
                rows = data.get(key)
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if not isinstance(row, Mapping) or not isinstance(row.get("id"), str):
                        continue
                    inner = row.get("message")
                    src = inner if isinstance(inner, Mapping) else row
                    for field in ("role", "kind", "type"):
                        token = src.get(field) or row.get(field)
                        if isinstance(token, str) and token.strip():
                            roles[row["id"].strip()] = token.strip().casefold()
                            break
        for entry in entries:
            if entry["role"] != "assistant":  # only this label was synthesized
                continue
            token = roles.get(entry["id"])
            if token in ("user", "human", "steer"):
                entry["role"] = "user"
            elif token in ("tool", "tool_result", "system"):
                entry["role"] = "system" if token == "system" else "tool"
        return entries

    def _apply_history_entries(self, entries: list[dict[str, Any]], *, notify: bool = True) -> None:
        """Merge and publish the same changes, whether seen first via HTTP or SSE.

        Even a new epoch's snapshot is a byte-bounded tail, not a replacement
        for the hydrated prefix. The asynchronous mirror can also lag live text.
        """
        if not entries:
            return
        merged = list(self._history_entries)
        pos_by_id = {str(e["id"]): idx for idx, e in enumerate(merged)}
        changes: list[tuple[str, str | None]] = []
        for entry in entries:
            eid = str(entry["id"])
            text = str(entry["text"])
            idx = pos_by_id.get(eid)
            previous = None
            if idx is None:
                pos_by_id[eid] = len(merged)
                merged.append(entry)
            else:
                previous = str(merged[idx]["text"])
                if previous == text:
                    # A typed SSE replay can repair a legacy history row without
                    # duplicating text the viewer already presented.
                    if merged[idx]["role"] != entry["role"]:
                        merged[idx] = entry
                    continue
                if previous.startswith(text):  # stale shorter prefix
                    continue
                merged[idx] = entry
            if notify and entry["role"] == "assistant":
                changes.append((text, previous))
        if len(merged) > 1000:
            merged = merged[-1000:]
        self._history_entries = merged
        self._history = cloud_history_to_messages(
            {
                "messages": [
                    {"id": e["id"], "role": e["role"], "text": e["text"], "content": e["content"]}
                    for e in merged
                ]
            }
        )
        # Publish only after history() reflects the complete batch.
        for text, previous in changes:
            message = Message(role="assistant", content=[TextContent(text=text)])
            if previous is None:
                self._emit_assistant_snapshot(message)
            else:
                self._emit(MessageUpdateEvent(message=message, delta=text.removeprefix(previous)))

    async def read(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = await self._checked(self._get_client().history(self.cloud_session_id, limit=200))
        return payload if isinstance(payload, dict) else {}

    async def snapshot(self) -> dict[str, Any]:
        detail = await self._checked(self._get_client().get_session(self.cloud_session_id))
        return dict(detail) if isinstance(detail, Mapping) else {}

    async def seed_history(self, messages: list[Message]) -> None:
        self._history = list(messages)

    # -- mutations (prompt / steer / rename / model / abort) ---------------

    async def prompt(
        self,
        text: str,
        images: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> str | None:
        """Send user text via `/steer` (wakes a hibernated session durably).

        Refusals raise a fresh `RemoteComputeError` whose message is the mapped
        locked safe copy (`cloud_refusal_copy_text`) — never raw `str(exc)` or
        server `message` prose, and never a bare snake_case code on TUI notices.
        """
        from local_operator.remote_compute.cloud_tiers import cloud_refusal_copy_text
        from local_operator.remote_compute.errors import (
            InvalidRequest,
            RemoteComputeError,
        )

        if images:
            from local_operator.remote_compute.cloud_tiers import CLOUD_COPY_EN

            raise InvalidRequest(
                CLOUD_COPY_EN["images.unsupported"],
                code="cloud_images_unsupported",
                status=400,
            )
        clean = (text or "").strip()
        if not clean:
            return None
        req_id = str(kwargs.get("request_id") or kwargs.get("client_message_id") or uuid.uuid4())
        try:
            result = await self._checked(
                self._get_client().steer(self.cloud_session_id, clean, request_id=req_id)
            )
        except LoginRequired as exc:
            raise RemoteComputeError(
                cloud_refusal_copy_text(exc, operation="steer"),
                code="login_required",
                status=401,
            ) from None
        except RemoteComputeError as exc:
            from local_operator.remote_compute.cloud_tiers import cloud_refusal_mapping

            mapping = cloud_refusal_mapping(
                getattr(exc, "code", None), status=exc.status, operation="steer"
            )
            if mapping.silent and not (
                mapping.compute_next_wake_hint
                and kwargs.get("operation") in ("patch", "patch_compute_mode")
            ):
                return None
            raise RemoteComputeError(
                cloud_refusal_copy_text(exc, operation="steer"),
                code=exc.code,
                status=exc.status,
                retry_after=exc.retry_after,
            ) from None
        user_msg = Message(role="user", content=[TextContent(text=clean)])
        self._history.append(user_msg)
        self._ensure_pump()
        return (
            str(result.get("command_id") or req_id) if isinstance(result, Mapping) else str(req_id)
        )

    def steer(self, text: str, images: Sequence[Any] | None = None) -> None:
        """Queue a steer onto the running loop (`delivery: queue` on server)."""
        loop = asyncio.get_running_loop()
        loop.create_task(self._steer_bg(text, images))

    async def _steer_bg(self, text: str, images: Sequence[Any] | None) -> None:
        try:
            await self.prompt(text, images)
        except Exception as exc:  # noqa: BLE001 — surfaced via handlers, never unhandled task
            from local_operator.remote_compute.cloud_tiers import (
                cloud_refusal_copy_text,
            )

            self._emit_notice(cloud_refusal_copy_text(exc, operation="steer"))

    def steer_message(self, message: Message) -> None:
        self.steer(message.text if hasattr(message, "text") else _text_from_blocks(message.content))

    def recall_steering(self, message: AgentMessage) -> bool:
        before = len(self._queued)
        self._queued[:] = [m for m in self._queued if m is not message]
        return len(self._queued) != before

    def queued_steering(self) -> list[AgentMessage]:
        return list(self._queued)

    async def set_conversation_name_async(self, text: str, *, user_set: bool = True) -> str:
        clean = text.strip()
        await self._checked(self._get_client().patch_session(self.cloud_session_id, title=clean))
        if self._name_holder is not None:
            self._name_holder.set(clean, user_set=user_set)
        if self._summary is not None:
            self._summary = dataclasses.replace(self._summary, title=clean)
        return clean

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        self._check_login()
        clean = text.strip()
        holder = self.conversation_name_state
        holder.set(clean, user_set=user_set)
        if self._summary is not None:
            self._summary = dataclasses.replace(self._summary, title=holder.text)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return holder.text

        async def _patch() -> None:
            try:
                await self._checked(
                    self._get_client().patch_session(self.cloud_session_id, title=holder.text)
                )
            except Exception:  # noqa: BLE001
                pass

        loop.create_task(_patch())
        return holder.text

    def set_model(
        self,
        model: ModelSpec,
        *,
        explicit: bool = False,
        **kwargs: Any,
    ) -> None:
        """Best-effort model note on cloud session metadata (no runner mid-turn model op)."""
        return None

    async def set_model_async(self, model: ModelSpec, *, explicit: bool = False) -> None:
        return None

    def set_goal(self, text: str) -> None:
        return None

    def abort(self, reason: str = "interrupted") -> None:
        loop = asyncio.get_running_loop()
        loop.create_task(self._abort_bg(mode="interrupt"))

    async def interrupt(self, mode: str = "interrupt") -> dict[str, Any]:
        return await self._checked(self._get_client().stop(self.cloud_session_id, mode=mode))

    async def _abort_bg(self, mode: str) -> None:
        try:
            await self._checked(self._get_client().stop(self.cloud_session_id, mode=mode))
        except Exception:  # noqa: BLE001
            pass

    def stop_session(self, mode: str = "hibernate") -> asyncio.Task[Any]:
        return asyncio.get_running_loop().create_task(self.interrupt(mode))

    async def wake(self) -> dict[str, Any]:
        res = await self._checked(self._get_client().wake(self.cloud_session_id))
        self._ensure_pump()
        return res

    async def patch_compute_mode(self, compute_mode: str) -> dict[str, Any]:
        res = await self._checked(
            self._get_client().patch_session(self.cloud_session_id, compute_mode=compute_mode)
        )
        self._ensure_pump()
        return res

    async def set_pinned(self, pinned: bool) -> dict[str, Any]:
        res = await self._checked(
            self._get_client().patch_session(self.cloud_session_id, pinned=bool(pinned))
        )
        if self._summary is not None:
            self._summary = dataclasses.replace(self._summary, pinned=bool(pinned))
        return res

    async def delete(self) -> dict[str, Any]:
        return await self._checked(self._get_client().delete_session(self.cloud_session_id))

    # -- no-op child / approval / utility hooks (cloud session owns runtime) ---

    def running_subagents(self) -> list[Any]:
        return []

    def cancel_subagents(self, reason: str = "interrupted") -> None:
        self.abort(reason)

    async def child_input(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("subagent management is handled inside the cloud session")

    async def child_set_model(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("subagent management is handled inside the cloud session")

    async def child_recall(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("subagent management is handled inside the cloud session")

    async def child_pause(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("subagent management is handled inside the cloud session")

    async def child_status(self, *args: Any, **kwargs: Any) -> Any:
        return {}

    async def compact_now(self) -> None:
        return None

    async def complete_once(self, system: str, prompt: str) -> str:
        raise RuntimeError("one-shot completion is not supported on cloud viewer sessions")

    async def complete_aside(self, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("aside completion is not supported on cloud viewer sessions")

    async def adopt_aside(self, messages: list[Message]) -> None:
        return None

    def set_approval_handler(self, handler: Any) -> None:
        self._approval_handler = handler

    def set_ask_handler(self, handler: Any) -> None:
        self._ask_handler = handler

    async def credential_op(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("credential operations run inside the cloud session itself")

    async def variables_op(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("variable operations run inside the cloud session itself")

    # -- events ------------------------------------------------------------

    def subscribe(self, handler: Callable[[Any], Any]) -> Callable[[], Any]:
        self._check_login()
        self._handlers.append(handler)
        self._ensure_pump()

        def _unsubscribe() -> None:
            # Slice filtering avoids list.remove (session-deletion guard).
            self._handlers[:] = [h for h in self._handlers if h is not handler]

        return _unsubscribe

    def _emit(self, event: Any) -> None:
        async def _drain_handler(a: Any) -> None:
            if self._current():
                await a
            elif inspect.iscoroutine(a):
                a.close()

        for h in list(self._handlers):
            try:
                res = h(event)
                if inspect.isawaitable(res):
                    asyncio.get_running_loop().create_task(_drain_handler(res))
            except Exception:  # noqa: BLE001 — one listener never breaks the pump
                pass

    def _emit_notice(self, text: str | None = None) -> None:
        # Surface stream interruption as turn end so the TUI loader never sticks;
        # emit a safe assistant/system notice row when mapped refusal text is given.
        self._streaming = False
        if text:
            try:
                from local_operator.harness.types import MessageEndEvent

                safe_msg = Message(role="assistant", content=[TextContent(text=text)])
                self._emit(MessageStartEvent(message=safe_msg))
                self._emit(MessageEndEvent(message=safe_msg))
            except Exception:  # noqa: BLE001
                pass
        self._emit(AgentEndEvent())

    def _ensure_pump(self) -> None:
        if self._closed or self._pump_task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._pump_task = loop.create_task(
            self._pump_loop(), name=f"cloud-viewer-{self.cloud_session_id}"
        )

    async def _pump_loop(self) -> None:
        """Consume `/stream` SSE with epoch/version tracking, idle watchdog and mirror resync.

        Never imposes a wall-clock lifetime cap on a healthy stream (replaces the old
        30s `asyncio.timeout`). Uses a 60s IDLE timeout per frame (P3 sends 15s
        heartbeats); on `CloudStreamGap` or socket drop, resyncs from Mongo mirror and
        reconnects with capped exponential backoff (1s -> 2s -> 4s -> 8s -> 15s).
        A status-only connection becoming ready gets one immediate runner handoff.
        """
        from local_operator.remote_compute.cloud_client import (
            CLOUD_SESSION_STATUSES,
            CloudStreamGap,
            StreamEpochTracker,
        )

        cursor: str | None = None
        backoff = 1.0
        tracker = StreamEpochTracker()
        # Only a first provisioning attach can transfer its immediate reopen.
        # A cursor can be absent even on a replacement or backed-off reconnect.
        first_attach = self._summary is not None and self._summary.status == "provisioning"
        reattach = False
        while not self._closed and self._handlers:
            # A replacement replaying the same transition must not hot-loop. Only
            # a normal (backed-off) reconnect earns another immediate handoff.
            replacement, reattach = reattach, False
            previous_status: str | None = None
            status_only = True
            gap = False
            had_frame = False
            try:
                if not self.is_sleeping or self._request_read is None:
                    self._refresh_requests_soon()
                if self.is_sleeping:
                    await self._poll_mirror_once()
                    if self._closed:
                        return
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                offered, first_attach = first_attach, False
                client = self._get_client()
                if offered:
                    stream_iter = client.stream(self.cloud_session_id, runner_handoff=True)
                else:
                    stream_iter = client.stream(self.cloud_session_id, cursor=cursor)
                while not self._closed and self._handlers:
                    try:
                        ev = await asyncio.wait_for(anext(stream_iter, None), timeout=60.0)
                    except asyncio.TimeoutError:
                        # 60s without even a heartbeat: reconnect rather than spin.
                        break
                    if not self._current():
                        await stream_iter.aclose()
                        return
                    if ev is None:
                        break
                    session = ev.data.get("session")
                    projection = ev.data.get("projection")
                    # A mismatched frame must neither consume the matching
                    # version/cursor nor redirect readiness to another session.
                    if any(
                        isinstance(part, Mapping)
                        and part.get("session_id", self.cloud_session_id) != self.cloud_session_id
                        for part in (ev.data, session, projection)
                    ):
                        continue
                    had_frame = True
                    backoff = 1.0
                    if getattr(ev, "event_id", None):
                        cursor = str(ev.event_id)
                        self._last_event_cursor = cursor
                    try:
                        disposition = tracker.accept(ev)
                    except CloudStreamGap:
                        gap = True
                        tracker = StreamEpochTracker()
                        await stream_iter.aclose()
                        break
                    if disposition == "stale":
                        continue
                    self._handle_stream_event(ev)
                    # Open already hydrated the mirror. An empty snapshot is
                    # normal during provisioning: read the queued status now,
                    # without a blocking detail/history refetch.
                    if replacement:
                        continue
                    # The server reads snapshot, status and runner separately.
                    # A running snapshot can precede a reclaim on this socket.
                    kind = ev.data.get("type") or ev.event
                    if not status_only or kind in ("heartbeat", "ping", "keepalive"):
                        continue
                    if kind not in ("snapshot", "session_status") or isinstance(
                        projection, Mapping
                    ):
                        status_only = False
                        continue
                    status = ev.data.get("status")
                    if not status and isinstance(session, Mapping):
                        status = session.get("status")
                    if not isinstance(status, str) or status not in CLOUD_SESSION_STATUSES:
                        continue
                    if status == "running" and previous_status not in (None, "running"):
                        # Only the ready frame can confirm a bind on this stream.
                        # Never probe a legacy socket by waiting for another read.
                        if (
                            not offered
                            or previous_status != "provisioning"
                            or kind != "session_status"
                            or ev.data.get("runner_stream") is not True
                        ):
                            await stream_iter.aclose()
                            reattach = True
                            break
                        # A confirmed handoff has spent the sole immediate reopen,
                        # even if status changes again before the first projection.
                        status_only = False
                        self.cloud_requests.invalidate()
                        self._refresh_requests_soon(rebind=True)
                    if status != "provisioning":
                        offered = False
                    previous_status = status
                if reattach:
                    continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — retry transient errors only
                if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
                    self._expire()
                    return
            finally:
                if not self._closed and not self.is_sleeping:
                    self.cloud_requests.invalidate()
            try:
                if gap:
                    await self.hydrate()  # resync summary and history in place of the usual poll
                else:
                    await self._poll_mirror_once()
            except Exception:  # noqa: BLE001
                pass
            if not self._closed and self._handlers:
                try:
                    await asyncio.wait_for(asyncio.sleep(backoff), timeout=backoff + 1)
                except asyncio.TimeoutError:
                    pass
                backoff = min(15.0, backoff * 2.0 if not had_frame else 1.0)

    def _handle_stream_event(self, ev: Any) -> None:
        """Translate a mirrored daemon SSE event into TUI `AgentEvent`s (exact kinds)."""
        if not self._current():
            return
        data = ev.data if isinstance(ev.data, dict) else {}
        raw_kind = str(data.get("type") or ev.event or "").casefold()
        if raw_kind in ("heartbeat", "ping", "keepalive"):
            return
        try:
            if "requests_v1" in data:
                page = data["requests_v1"]
                if not isinstance(page, dict):
                    raise wire.refusal(502)
                if page.get("next_cursor"):
                    # Repeated transcript frames neither cancel an in-flight
                    # continuation nor demote an already hydrated second page.
                    changed = self._apply_request_prefix(page, _request_page_key(page))
                    idle = self._request_read is None or self._request_read.done()
                    if changed or (idle and self.cloud_requests.partial):
                        self._refresh_requests_soon(page)
                else:
                    self.cloud_requests.apply(page)
            elif raw_kind in ("projection", "projection_delta", "snapshot"):
                projection = data.get("projection", data)
                if isinstance(projection, dict):
                    self.cloud_requests.legacy(projection)
            elif raw_kind == "session_status" and data.get("status") in SLEEPING_CLOUD_STATUSES:
                self.cloud_requests.invalidate()
        except ValueError:
            self.cloud_requests.invalidate()
            self._refresh_requests_soon()
        if raw_kind == "snapshot" and isinstance(data.get("session"), Mapping):
            self._merge_summary_from_mapping(data["session"])
        # Projection / snapshot frames carry mirror messages — upsert by stable id.
        if (
            raw_kind in ("projection", "projection_delta", "snapshot")
            or isinstance(data.get("projection"), Mapping)
            or isinstance(data.get("messages_tail"), list)
            or isinstance(data.get("messages"), list)
        ):
            if raw_kind != "snapshot":
                self._merge_summary_from_mapping(
                    data.get("projection")
                    if isinstance(data.get("projection"), Mapping)
                    and isinstance(data["projection"].get("session"), Mapping)
                    else {}
                )
            self._apply_history_entries(cloud_history_entries(data))
            return
        if raw_kind == "session_status":
            patch: dict[str, Any] = {}
            if isinstance(data.get("session"), Mapping):
                patch.update(data["session"])
            for k in ("status", "compute_mode", "observed_pool", "restore_state"):
                if isinstance(data.get(k), str) and data.get(k):
                    patch[k] = data[k]
            if patch:
                self._merge_summary_from_mapping(patch)
            return

        if raw_kind in ("turn_start", "agent_start", "message_start"):
            if not self._streaming:
                self._streaming = True
                self._emit(AgentStartEvent())
                self._emit(TurnStartEvent())
            return

        if raw_kind in ("message_delta", "text_delta", "content_delta", "message_update"):
            delta = data.get("delta") if isinstance(data.get("delta"), str) else data.get("text")
            if isinstance(delta, str) and delta:
                if not self._streaming:
                    self._streaming = True
                    self._emit(AgentStartEvent())
                    self._emit(TurnStartEvent())
                msg = Message(role="assistant", content=[TextContent(text=delta)])
                self._emit(MessageUpdateEvent(message=msg, delta=delta))
            return

        if raw_kind in ("turn_end", "turn_complete", "turn_completed", "agent_end", "idle"):
            was = self._streaming
            self._streaming = False
            if was:
                self._emit(TurnEndEvent())
            self._emit(AgentEndEvent())
            if self._handlers:
                asyncio.get_running_loop().create_task(self._refresh_mirror_best_effort())

    async def _poll_mirror_once(self, seen: set[str] | None = None) -> None:
        try:
            payload = await self._checked(
                self._get_client().history(self.cloud_session_id, limit=200)
            )
        except Exception:  # noqa: BLE001
            return
        self._apply_history_entries(self._history_page_entries(payload))

    async def _refresh_mirror_best_effort(self) -> None:
        try:
            await self.hydrate()
        except Exception:  # noqa: BLE001
            pass

    def _merge_summary_from_mapping(self, patch: Any) -> None:
        """Merge a frame `session` summary patch into `_summary` without raising."""
        if not isinstance(patch, Mapping) or not patch:
            return
        if self._summary is None:
            from local_operator.remote_compute.cloud_client import CloudSessionSummary

            try:
                data = dict(patch)
                data.setdefault("session_id", self.cloud_session_id)
                data.setdefault("status", "running")
                data.setdefault("compute_mode", "cheap")
                self._summary = CloudSessionSummary.from_dict(data)
            except Exception:  # noqa: BLE001 — partial summary is decoration only
                pass
            return
        known: dict[str, Any] = {}
        for k in (
            "title",
            "compute_mode",
            "status",
            "observed_pool",
            "restore_state",
            "pinned",
            "model",
        ):
            if k in patch and patch[k] is not None:
                known[k] = patch[k]
        if known:
            try:
                if "status" in known:
                    # dataclasses.replace doesn't coerce wire strings. Losing
                    # the enum breaks to_dict() in is_sleeping on every retry.
                    from local_operator.remote_compute.cloud_client import (
                        CloudSessionStatus,
                    )

                    known["status"] = CloudSessionStatus(known["status"])
                self._summary = dataclasses.replace(self._summary, **known)
            except Exception:  # noqa: BLE001
                pass

    def _emit_assistant_snapshot(self, m: Message) -> None:
        try:
            from local_operator.harness.types import MessageEndEvent

            self._emit(MessageStartEvent(message=m))
            self._emit(MessageEndEvent(message=m))
        except Exception:  # noqa: BLE001
            pass

    # -- `AttachedSession` surface used by DesktopSessionBridge / pool -------

    @property
    def is_cold(self) -> bool:
        return False

    @property
    def attaching(self) -> bool:
        return False

    @property
    def verified_at(self) -> float:
        return time.time()

    @property
    def history_before_token(self) -> None:
        return None

    @property
    def owner_reachable(self) -> bool:
        return True

    @property
    def recovering(self) -> bool:
        return False

    def session_was_stopped(self) -> bool:
        return False

    def history_entry_times(self) -> dict[str, float]:
        return {}

    async def load_older_display_page(self, *args: Any, **kwargs: Any) -> None:
        await self.hydrate()
        return None

    async def attach_existing(self, *args: Any, **kwargs: Any) -> "CloudSessionFacade":
        await self.hydrate()
        return self

    async def attach(self, *args: Any, **kwargs: Any) -> "CloudSessionFacade":
        return await self.attach_existing(*args, **kwargs)

    async def engage_in_flight(self, *args: Any, **kwargs: Any) -> "CloudSessionFacade":
        return await self.attach_existing(*args, **kwargs)

    async def verify_live(self, *args: Any, **kwargs: Any) -> bool:
        return True

    async def warm_runtime(self, *args: Any, **kwargs: Any) -> bool:
        await self.hydrate()
        return True

    def update_desktop_watch(self, *args: Any, **kwargs: Any) -> None:
        return None

    def withdraw_desktop_watch(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def route_shared_slash(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def branch(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("branch is not supported on Radient Cloud")

    async def close(self) -> None:
        await self.aclose()


def cloud_facade_for(session_id: str, **kwargs: Any) -> CloudSessionFacade:
    """Construct a `CloudSessionFacade` for a `cloud:<id>` or bare server ID."""
    return CloudSessionFacade(bare_cloud_session_id(session_id), **kwargs)


async def open_cloud_facade(
    session_id: str,
    *,
    client: CloudComputeClient | None = None,
    expected_login: CloudLogin | None = None,
    config_dir: Path | None = None,
    summary: CloudSessionSummary | Mapping[str, Any] | None = None,
) -> CloudSessionFacade:
    """Build and hydrate a `CloudSessionFacade` for `open_remote_viewer`/BFF open.

    Hydration reads Mongo mirror only — never starts a VM. On hydration failure
    still returns the facade (empty history) so transient server blips never
    block opening a listed conversation.
    """
    bare = bare_cloud_session_id(session_id)
    fac = CloudSessionFacade(
        bare,
        client=client,
        expected_login=expected_login,
        summary=summary,
        config_dir=config_dir,
    )
    try:
        await fac.hydrate()
    except Exception as exc:  # noqa: BLE001 — auth failures propagate; transient blips keep cached
        if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
            if fac._login is not None:
                cloud_listing_cache().invalidate(fac._login)
            await fac.aclose()
            raise
        logger.debug("cloud facade initial history read failed: %s", type(exc).__name__)
    return fac
