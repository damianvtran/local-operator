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
import dataclasses
import datetime as dt
import inspect
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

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
from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudSessionSummary,
)
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_BRAND,
    CLOUD_HOST_KIND,
    CLOUD_ID_PREFIX,
    CLOUD_LOCALITY,
)

logger = logging.getLogger(__name__)

#: Server lifecycle buckets (`CloudSession.status` enum — RFC §5).
SLEEPING_CLOUD_STATUSES: frozenset[str] = frozenset({"hibernated", "capacity_unavailable"})
TERMINAL_CLOUD_STATUSES: frozenset[str] = frozenset({"deleting", "deleted", "failed"})
RUNNING_CLOUD_STATUSES: frozenset[str] = frozenset(
    {"provisioning", "running", "hibernating", "reclaiming"}
)

#: Max pages fetched on a sidebar refresh (100/page = 500 account sessions).
_CLOUD_LIST_MAX_PAGES = 5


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
    """Extract bare server `session_id` from `cloud:<id>` or bare `<id>`."""
    raw = str(session_id or "").strip()
    if raw.startswith(CLOUD_ID_PREFIX):
        raw = raw[len(CLOUD_ID_PREFIX) :]
    if not raw:
        raise ValueError("cloud session_id must be non-empty")
    return raw


def _summary_dict(summary: CloudSessionSummary | Mapping[str, Any]) -> dict[str, Any]:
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
        live_state="running" if status == "running" else "",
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
        self._summaries: list[CloudSessionSummary] = []
        self._fetched_at: float = 0.0
        self._last_error: bool = False

    def snapshot(self) -> tuple[list[CloudSessionSummary], bool]:
        with self._lock:
            fresh = (
                (time.monotonic() - self._fetched_at) < self.ttl_s if self._fetched_at else False
            )
            return list(self._summaries), (self._last_error and not fresh)

    def _store_success(self, rows: list[CloudSessionSummary]) -> None:
        with self._lock:
            self._summaries = list(rows)
            self._fetched_at = time.monotonic()
            self._last_error = False

    def _store_error(self) -> None:
        with self._lock:
            self._last_error = True

    async def alist(
        self,
        *,
        force: bool = False,
        client_factory: Callable[[], CloudComputeClient] | None = None,
        query: str = "",
        limit: int = 500,
    ) -> tuple[list[CloudSessionSummary], bool]:
        """Async refresh returning `(summaries, degraded_cloud_listing)`.

        `degraded_cloud_listing` is True iff the upstream read failed and the
        returned rows are stale cache (possibly empty) rather than a fresh read.
        """
        cached, _ = self.snapshot()
        if not force and cached and self._is_fresh():
            return self._filter(cached, query, limit), False
        try:
            rows = await self._fetch_all(client_factory=client_factory)
        except Exception as exc:  # noqa: BLE001 — never crash sidebar on listing failure
            code = getattr(exc, "code", None) or type(exc).__name__
            logger.debug("cloud session listing unavailable: %s", code)
            self._store_error()
            stale, _ = self.snapshot()
            return self._filter(stale, query, limit), True
        self._store_success(rows)
        return self._filter(rows, query, limit), False

    def list_sync(
        self,
        *,
        force: bool = False,
        client_factory: Callable[[], CloudComputeClient] | None = None,
        query: str = "",
        limit: int = 500,
    ) -> tuple[list[CloudSessionSummary], bool]:
        """Sync wrapper for worker-thread callers (TUI sidebar, `remote_row_for`).

        Never raises into a running event loop: if called on a thread that already
        has one running, serves cache without blocking the loop (async callers
        should use :meth:`alist`).
        """
        cached, degraded = self.snapshot()
        fresh = self._is_fresh()
        if not force and (fresh or cached):
            if not fresh and not force:
                # Stale cache served without refresh; report cached error state only.
                pass
            return self._filter(cached, query, limit), degraded
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # Inside a running event loop: never `asyncio.run` (would raise).
            return cached, degraded or self._last_error
        try:
            return asyncio.run(
                self.alist(
                    force=force,
                    client_factory=client_factory,
                    query=query,
                    limit=limit,
                )
            )
        except Exception:  # noqa: BLE001 — sync boundary guard
            return cached, True

    def _is_fresh(self) -> bool:
        with self._lock:
            return bool(self._fetched_at) and (time.monotonic() - self._fetched_at) < self.ttl_s

    @staticmethod
    def _filter(
        rows: Sequence[CloudSessionSummary], query: str, limit: int
    ) -> list[CloudSessionSummary]:
        out = list(rows)
        q = (query or "").strip().casefold()
        if q:
            out = [
                r
                for r in out
                if q in (r.title or "").casefold()
                or q in r.session_id.casefold()
                or q in (r.repo_label or "").casefold()
            ]
        return out[: max(0, int(limit))]

    async def _fetch_all(
        self, *, client_factory: Callable[[], CloudComputeClient] | None = None
    ) -> list[CloudSessionSummary]:
        client = (client_factory or (lambda: CloudComputeClient()))()
        rows: list[CloudSessionSummary] = []
        cursor: str | None = None
        try:
            for _ in range(_CLOUD_LIST_MAX_PAGES):
                page = await client.list_sessions(cursor=cursor, limit=100, include_archived=False)
                rows.extend(page.sessions)
                cursor = page.next_cursor
                if not cursor:
                    break
        finally:
            await client.aclose()
        return rows

    def find_sync(
        self,
        session_id: str,
        *,
        client_factory: Callable[[], CloudComputeClient] | None = None,
    ) -> CloudSessionSummary | None:
        """Find a summary by `cloud:<id>` or bare id, with at most one fresh read."""
        bare = bare_cloud_session_id(session_id)
        with self._lock:
            for s in self._summaries:
                if s.session_id == bare:
                    return s
        # A `cloud:`-prefixed id is never a local session id: pay one TTL-bypass
        # read on cache miss so a just-created session is found immediately.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            return None
        rows, _ = self.list_sync(force=True, client_factory=client_factory)
        for s in rows:
            if s.session_id == bare:
                return s
        return None


_CLOUD_CACHE = CloudListingCache()


def cloud_listing_cache() -> CloudListingCache:
    """The process-wide sidebar/open cloud listing cache."""
    return _CLOUD_CACHE


def reset_cloud_listing_cache_for_tests() -> None:
    global _CLOUD_CACHE
    _CLOUD_CACHE = CloudListingCache()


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


def cloud_history_to_messages(payload: Any) -> list[Message]:
    """Convert server `/history` mirror items into `Message` rows for TUI paint.

    Handles both `{messages: [...]}` and `{entries: [...]}` / `{events: [...]}`
    mirror shapes, keeping only `user`/`assistant`/`tool` LLM-visible rows with
    non-empty text so the conversation renders cleanly.
    """
    if isinstance(payload, list):
        items: list[Any] = payload
    elif isinstance(payload, Mapping):
        items = []
        for key in ("messages", "entries", "events", "items", "history"):
            v = payload.get(key)
            if isinstance(v, list):
                items = v
                break
    else:
        items = []
    out: list[Message] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        role = str(it.get("role") or "")
        if role not in ("user", "assistant", "tool"):
            t = str(it.get("type") or it.get("kind") or "").casefold()
            if "user" in t:
                role = "user"
            elif "assistant" in t or "message" in t:
                role = "assistant"
            else:
                continue
        text = (
            it.get("text")
            if isinstance(it.get("text"), str)
            else _text_from_blocks(it.get("content"))
        )
        if not text:
            continue
        msg_kwargs: dict[str, Any] = {"role": role, "content": [TextContent(text=text)]}
        if role == "tool":
            msg_kwargs["tool_call_id"] = str(it.get("tool_call_id") or "") or None
            if msg_kwargs["tool_call_id"] is None:
                # `Message.tool_call_id` optional; skip tool rows without a call id.
                continue
        try:
            out.append(Message(**msg_kwargs))
        except Exception:  # noqa: BLE001 — malformed mirror row never breaks open
            continue
    return out


# -- `CloudSessionFacade` (SessionProtocol + AttachedSession viewer surface) ---


@dataclasses.dataclass
class CloudFrontendState:
    """Minimal `frontend_state` shape TUI watcher reads (`jobs`, etc.)."""

    jobs: tuple[Any, ...] = ()
    context_tokens: int = 0
    context_is_estimate: bool = True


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
        summary: CloudSessionSummary | Mapping[str, Any] | None = None,
        config_dir: Path | None = None,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.cloud_session_id = bare_cloud_session_id(cloud_session_id)
        self.session_id = cloud_row_id(self.cloud_session_id)
        self._client = client
        self._owns_client = client is None
        if summary is None:
            self._summary: CloudSessionSummary | None = None
        elif isinstance(summary, CloudSessionSummary):
            self._summary = summary
        else:
            self._summary = CloudSessionSummary.from_dict(dict(summary))
        self._config_dir = config_dir
        self._poll_interval_s = float(poll_interval_s)
        self._history: list[Message] = []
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

    # -- lifecycle / client ------------------------------------------------

    def _get_client(self) -> CloudComputeClient:
        if self._client is None:
            self._client = CloudComputeClient()
        return self._client

    async def aclose(self) -> None:
        await self.dispose()

    async def dispose(self) -> None:
        """Detach viewer subscriptions and close owned client; never stops cloud VM."""
        self._closed = True
        self._handlers.clear()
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
        return self._summary

    @property
    def is_sleeping(self) -> bool:
        if self._summary is None:
            return False
        return cloud_summary_is_sleeping(self._summary.to_dict())

    @property
    def model(self) -> ModelSpec:
        model_id = ""
        if self._summary is not None and self._summary.model:
            model_id = str(self._summary.model)
        if "/" in model_id:
            model_id = model_id.split("/", 1)[1]
        return ModelSpec(
            provider="radient",
            model_id=model_id or "radient-cloud",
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
        return (self._summary.title if self._summary and self._summary.title else "") or ""

    @property
    def conversation_name_state(self) -> Any:
        from local_operator.session.naming import ConversationName

        holder = self._name_holder
        if holder is None:
            holder = ConversationName(text=self.conversation_name, user_set=False)
            self._name_holder = holder
        return holder

    @property
    def frontend_state(self) -> CloudFrontendState:
        return CloudFrontendState()

    @property
    def frontend_state_reference(self) -> tuple[None, CloudFrontendState]:
        return None, CloudFrontendState()

    # -- history / hydrate -------------------------------------------------

    def history(self) -> list[AgentMessage]:
        return list(self._history)

    async def hydrate(self) -> None:
        """Refresh summary + mirrored transcript from Mongo (never wakes VM)."""
        client = self._get_client()
        try:
            detail = await client.get_session(self.cloud_session_id)
            if isinstance(detail, Mapping):
                sdata = (
                    detail.get("session") if isinstance(detail.get("session"), Mapping) else detail
                )
                if isinstance(sdata, Mapping) and "session_id" in sdata:
                    self._summary = CloudSessionSummary.from_dict(dict(sdata))
        except Exception:  # noqa: BLE001 — summary refresh best-effort; history still readable
            pass
        payload = await client.history(self.cloud_session_id, limit=200)
        msgs = cloud_history_to_messages(payload)
        if msgs or not self._history:
            self._history = msgs

    async def read(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = await self._get_client().history(self.cloud_session_id, limit=200)
        return payload if isinstance(payload, dict) else {}

    async def snapshot(self) -> dict[str, Any]:
        detail = await self._get_client().get_session(self.cloud_session_id)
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
        """Send user text via `/steer` (wakes a hibernated session durably)."""
        if images:
            from local_operator.remote_compute.errors import InvalidRequest

            raise InvalidRequest(
                "cloud_images_unsupported", code="cloud_images_unsupported", status=400
            )
        clean = (text or "").strip()
        if not clean:
            return None
        req_id = str(kwargs.get("request_id") or kwargs.get("client_message_id") or uuid.uuid4())
        result = await self._get_client().steer(
            self.cloud_session_id,
            clean,
            request_id=req_id,
        )
        self._history.append(Message(role="user", content=[TextContent(text=clean)]))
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
            self._emit_notice(getattr(exc, "code", None) or type(exc).__name__)

    def steer_message(self, message: Message) -> None:
        self.steer(message.text if hasattr(message, "text") else _text_from_blocks(message.content))

    def recall_steering(self, message: AgentMessage) -> bool:
        if message in self._queued:
            self._queued.remove(message)
            return True
        return False

    def queued_steering(self) -> list[AgentMessage]:
        return list(self._queued)

    async def set_conversation_name_async(self, text: str, *, user_set: bool = True) -> str:
        clean = text.strip()
        await self._get_client().patch_session(self.cloud_session_id, title=clean)
        if self._name_holder is not None:
            self._name_holder.set(clean, user_set=user_set)
        if self._summary is not None:
            self._summary = dataclasses.replace(self._summary, title=clean)
        return clean

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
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
                await self._get_client().patch_session(self.cloud_session_id, title=holder.text)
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
        return await self._get_client().stop(self.cloud_session_id, mode=mode)

    async def _abort_bg(self, mode: str) -> None:
        try:
            await self._get_client().stop(self.cloud_session_id, mode=mode)
        except Exception:  # noqa: BLE001
            pass

    def stop_session(self, mode: str = "hibernate") -> asyncio.Task[Any]:
        return asyncio.get_running_loop().create_task(
            self._get_client().stop(self.cloud_session_id, mode=mode)
        )

    async def wake(self) -> dict[str, Any]:
        res = await self._get_client().wake(self.cloud_session_id)
        self._ensure_pump()
        return res

    async def patch_compute_mode(self, compute_mode: str) -> dict[str, Any]:
        res = await self._get_client().patch_session(
            self.cloud_session_id, compute_mode=compute_mode
        )
        self._ensure_pump()
        return res

    async def set_pinned(self, pinned: bool) -> dict[str, Any]:
        res = await self._get_client().patch_session(self.cloud_session_id, pinned=bool(pinned))
        if self._summary is not None:
            self._summary = dataclasses.replace(self._summary, pinned=bool(pinned))
        return res

    async def delete(self) -> dict[str, Any]:
        return await self._get_client().delete_session(self.cloud_session_id)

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
        self._handlers.append(handler)
        self._ensure_pump()

        def _unsubscribe() -> None:
            if handler in self._handlers:
                self._handlers.remove(handler)

        return _unsubscribe

    def _emit(self, event: Any) -> None:
        async def _drain_handler(a: Any) -> None:
            await a

        for h in list(self._handlers):
            try:
                res = h(event)
                if inspect.isawaitable(res):
                    asyncio.get_running_loop().create_task(_drain_handler(res))
            except Exception:  # noqa: BLE001 — one listener never breaks the pump
                pass

    def _emit_notice(self, code: str) -> None:
        # Surface stream interruption as turn end so the TUI loader never sticks;
        # refusal display is keyed by code from `/steer`, never raw stream prose.
        self._streaming = False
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
        """Consume `/stream` SSE when running; fall back to 2 s mirror poll otherwise.

        Hibernated/provisioning sessions often lack a live runner stream — server
        `/stream` answers non-2xx there. We catch that and poll Mongo mirror
        (read-only, never wakes VM) so opening a hibernated chat shows history
        immediately and updates quietly if a turn starts later.
        """
        cursor: str | None = None
        seen_mirror_keys: set[str] = set()
        while not self._closed and self._handlers:
            try:
                if self.is_sleeping:
                    await self._poll_mirror_once(seen_mirror_keys)
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                async with asyncio.timeout(30.0):
                    async for ev in self._get_client().stream(self.cloud_session_id):
                        if self._closed or not self._handlers:
                            return
                        if ev.event_id:
                            cursor = ev.event_id
                            self._last_event_cursor = cursor
                        self._handle_stream_event(ev)
                        if self.is_sleeping:
                            break
            except asyncio.CancelledError:
                raise
            except (
                Exception
            ):  # noqa: BLE001 — stream unavailable (sleeping/restarting): poll mirror
                pass
            try:
                await self._poll_mirror_once(seen_mirror_keys)
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(self._poll_interval_s)

    def _handle_stream_event(self, ev: Any) -> None:
        """Translate a mirrored daemon SSE event into TUI `AgentEvent`s."""
        data = ev.data if isinstance(ev.data, dict) else {}
        kind = str(data.get("type") or data.get("event") or ev.event or "").casefold()
        if any(tok in kind for tok in ("turn_start", "agent_start", "message_start", "prompt")):
            if not self._streaming:
                self._streaming = True
                self._emit(AgentStartEvent())
                self._emit(TurnStartEvent())
        if any(tok in kind for tok in ("delta", "text", "content")) and not any(
            tok in kind for tok in ("end", "complete", "start")
        ):
            delta = data.get("delta") if isinstance(data.get("delta"), str) else data.get("text")
            if isinstance(delta, str) and delta:
                if not self._streaming:
                    self._streaming = True
                    self._emit(AgentStartEvent())
                msg = Message(role="assistant", content=[TextContent(text=delta)])
                self._emit(MessageUpdateEvent(message=msg, delta=delta))
        if (
            any(tok in kind for tok in ("turn_end", "turn_complete", "agent_end", "idle"))
            or kind == "turn_end"
        ):
            self._streaming = False
            self._emit(TurnEndEvent())
            self._emit(AgentEndEvent())
            asyncio.get_running_loop().create_task(self._refresh_mirror_silent())

    async def _poll_mirror_once(self, seen: set[str]) -> None:
        try:
            payload = await self._get_client().history(self.cloud_session_id, limit=200)
        except Exception:  # noqa: BLE001
            return
        msgs = cloud_history_to_messages(payload)
        if msgs:
            prev_count = len(self._history)
            self._history = msgs
            if len(msgs) > prev_count:
                for m in msgs[prev_count:]:
                    if m.role == "assistant":
                        self._emit_assistant_snapshot(m)

    async def _refresh_mirror_silent(self) -> None:
        try:
            await self.hydrate()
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
        summary=summary,
        config_dir=config_dir,
    )
    try:
        await fac.hydrate()
    except (
        Exception
    ) as exc:  # noqa: BLE001 — open succeeds with cached summary; prompt surfaces live errors
        logger.debug("cloud facade initial history read failed: %s", type(exc).__name__)
    return fac
