"""The per-session code-request surface: what did this conversation do with PRs?

Two routes, one question each:

- ``GET  /v1/desktop/sessions/{session_id}/code-requests`` — this session's code
  requests, from the derived index MERGED with the fetch cache (state, lanes,
  CI). ``?include=mentions_tool`` expands the refs the scan collapsed because
  they appeared only in tool output.
- ``POST /v1/desktop/sessions/{session_id}/code-requests/refresh`` — the UI's
  refresh affordance, answered 202: it rescans the journal here and queues the
  FETCH half as a background pass (``force`` bypasses TTLs but not a cooling
  host), whose completion moves the index revision the feed frame carries.

**Why these routes do NOT take a session bridge.** Every other per-session desktop read
goes through ``host(request).session(...)`` because it needs the session's live state.
This one does not: the whole point of the derived index is that a cold reader can answer
without opening a session, and the index lives OUTSIDE the session directory for exactly
that reason. So the door is not involved, no bridge is built, and a session whose
runtime is asleep answers as fast as a live one. The refresh path is the same shape: it
runs the scanner against the journal on a worker thread, which needs the session's
directory and nothing else.

**GET never blocks on the network** or scans the journal inline. A journal
that has moved since the last scan gets a background refresh started
(``asyncio.create_task`` over the scanner's own thread hop) while the response carries
the last known rows and ``scan_state: "refreshing"``. On top of that, eligible rows —
dirty, past their TTL, or never fetched — schedule ONE single-flight FETCH pass whose
result reaches the client through the feed frame and the next GET. A listing may
still need hundreds of fetch-cache probes. Share pending reads and bound their
concurrency across sessions to keep polling from monopolising server workers.

**What the caller may trust.** ``rows`` is derived, never authoritative: the event rows
in the transcript are the record, this file is a projection of them, and the fetch cache
is a revalidation of that projection against the forge. A deleted index heals on the
next scan, which is why the route reports ``scan_state`` rather than pretending the
answer is live.
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
import weakref
from pathlib import Path
from typing import Annotated, Any, Mapping

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi import Query, Request
from pydantic import BaseModel, ConfigDict, Field

from local_operator.code_requests import cache as code_requests_cache
from local_operator.code_requests import ledger, rounds, service
from local_operator.code_requests.hook import load_context_async
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_code_requests import (
    CodeRequestListing,
    CodeRequestRefreshReceipt,
    CodeRequestRow,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import reply
from local_operator.server.utils.executors import run_background
from local_operator.server.utils.shared_reads import SharedReads

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Desktop code requests"], dependencies=[Depends(require_desktop)])

#: The session-id shape every desktop session route declares, so a malformed handle is
#: refused by FastAPI before any handler runs.
SessionID = Annotated[str, PathParam(pattern=r"^[a-f0-9]{12}$")]

#: In-flight background scans, keyed by ``(config_dir, session_id)``. Single-flight per
#: session: a poll that arrives while a scan runs joins it rather than queueing another,
#: which is what keeps a 1 s client poll from becoming a 1 s disk scan. The strong
#: reference is held here on purpose — a bare ``create_task`` has only a weak referent and
#: can be collected mid-flight (the pattern ``transcript_index.start_refresh`` uses).
_IN_FLIGHT: dict[tuple[str, str], asyncio.Task[Any]] = {}
#: Tracks which in-flight tasks were started with ``force=True`` so a forced
#: ``POST .../refresh`` waits for a non-force scan and runs one forced scan
#: instead of running two scans for the same session concurrently.
_IN_FLIGHT_FORCE: dict[tuple[str, str], bool] = {}
#: Monotonic generation per started scan task so ``POST .../refresh`` only
#: coalesces onto a task started *after* the request arrived (never onto a scan
#: that was already reading before a fresh transcript append landed).
_IN_FLIGHT_GEN: dict[tuple[str, str], int] = {}
_SCAN_SEQ = 0
#: Count of active ``POST .../refresh`` callers waiting to launch a ``force=True``
#: scan for a session; concurrent ``GET`` tasks started in the handoff gap are
#: promoted to ``force=True`` so polling cannot starve forced refreshes.
_FORCE_WAITERS: dict[tuple[str, str], int] = {}
#: Cross-session scan concurrency cap, lazily bound per running event loop so a
#: burst of cold GETs/POSTs across many tabs cannot flood the default executor.
_SCAN_CONCURRENCY = 2
_SCAN_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _scan_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _SCAN_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_SCAN_CONCURRENCY)
        _SCAN_SEMAPHORES[loop] = sem
    return sem


#: Single-flight background fetch-plan/schedule kicks, keyed by ``(config_dir, session_id)``.
_FETCH_KICKS: dict[tuple[str, str], asyncio.Task[Any]] = {}
#: Maximum attention rows returned on ``?summary_only=1`` (keeps closed-drawer
#: badge reads under ~2 KB even for 1,000+ ref sessions).
_SUMMARY_ATTENTION_LIMIT = 5


class RefreshBody(BaseModel):
    """``POST …/refresh`` body.

    ``extra="forbid"``: the fields are the contract, and a caller that misspells ``force``
    should learn that from a 422 rather than from a refresh that silently ignored it.
    """

    model_config = ConfigDict(extra="forbid")

    keys: list[str] = Field(default_factory=list)
    force: bool = False


def _config_dir(request: Request) -> Path:
    return Path(request.app.state.config_manager.config_dir)


def _session_dir(config_dir: Path, session_id: str) -> Path:
    return config_dir / "sessions" / session_id


def _session_exists(config_dir: Path, session_id: str) -> bool:
    return _session_dir(config_dir, session_id).is_dir()


def _revision(entry: Mapping[str, Any] | None) -> int:
    """A monotone per-session token for the index as it stands.

    Milliseconds of the index's own ``updated_at``, which the writer stamps from the
    wall clock: every rewrite moves it forward, and a client comparing two reads can tell
    "the list changed" from "the stream stuttered". Not a counter in memory, because a
    reader that never opened the session has to be able to derive it — and not the file's
    mtime, because a restore-from-backup sets that backwards.
    """
    if entry is None:
        return 0
    try:
        return int(float(entry.get("updated_at") or 0) * 1000)
    except (TypeError, ValueError):
        return 0


def _row_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """One merged row (index facts + fetch overlay) as the wire model takes it.

    ``raw`` is a :func:`service.view_row` output: the index row's flat ref
    fields and relations, the folded ``mentions`` list, and — once the fetch
    cache has data for the ref — ``summary``/``lanes``/``fetched_at``/
    ``stale``/``refresh_error``. This function folds the mentions into the
    single ``mention`` object the client draws and otherwise passes the fields
    it lists through; the model tolerates extras (``extra="allow"``), but a
    new wire field must still be added to the tuple below or it is silently
    dropped here.
    """
    mentions: list[Any] = raw["mentions"] if isinstance(raw.get("mentions"), list) else []
    sources = [str(item.get("source")) for item in mentions if isinstance(item, Mapping)]
    last_at = None
    count = 0
    first_at = None
    for item in mentions:
        if not isinstance(item, Mapping):
            continue
        try:
            count += int(item.get("count") or 0)
        except (TypeError, ValueError):
            continue
        for key, current in (("first_at", first_at), ("last_at", last_at)):
            value = item.get(key)
            if not isinstance(value, (int, float)):
                continue
            if key == "first_at":
                first_at = value if current is None else min(current, value)
            else:
                last_at = value if current is None else max(current, value)
    row: dict[str, Any] = {
        "key": str(raw.get("key") or ""),
        "url": str(raw.get("url") or ""),
        "forge": str(raw.get("forge") or ""),
        "host": str(raw.get("host") or ""),
        "project": str(raw.get("project") or ""),
        "number": int(raw.get("number") or 0),
        "relation": str(raw.get("relation") or "mentioned"),
        "relations": list(raw.get("relations") or []),
        "acted": list(raw.get("acts") or []),
        "mention": {"sources": sources, "count": count, "first_at": first_at, "last_at": last_at},
        "link_only": bool(raw.get("link_only", True)),
        "first_at": raw.get("first_at"),
        "last_at": raw.get("last_at"),
    }
    for key in (
        "via",
        "inherited_from",
        "unknown_reason",
        "evidence",
        "reason",
        "link_only_hint",
        "fetch_state",
        "cooling_until",
        "summary",
        "lanes",
        "fetched_at",
        "stale",
        "refresh_error",
    ):
        if raw.get(key) is not None:
            row[key] = raw[key]
    return row


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return 0
        return int(value) if value > 0 else 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def _safe_ts(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return 0.0
    return parsed


def _summarize_rows(
    config_dir: Path,
    rows: list[Mapping[str, Any]],
) -> tuple[int, int, dict[str, int], str | None, list[CodeRequestRow]]:
    """Compute opened/mentioned counts, breakdown, ``attention_cause``, and compact rows.

    Read each entry once but defer ``service.view_row()`` (including markdown
    cleanup and wire metadata) to the few rows the badge can actually return.
    Count only what a full listing exposes:
    - ``opened_count`` / ``mentioned_count`` mirror desktop ``groupRows()``
      (``relation != "mentioned"`` vs ``relation == "mentioned"``).
    - CI failure reads ``entry["ci"]["status"]`` (all three forge adapters
      emit ``status``, not ``state``) or positive ``entry["ci"]["failed"]``.
    - Review findings read ``entry["lanes"]`` for ``rounds.STATE_FINDINGS_OPEN``.
    """
    opened_count = 0
    mentioned_count = 0
    counts = {
        "total": len(rows),
        "opened": 0,
        "mentioned": 0,
        "open": 0,
        "merged": 0,
        "closed": 0,
        "draft": 0,
        "link_only": 0,
        "ci_failed": 0,
        "findings_open": 0,
        "needs_attention": 0,
    }
    scored: list[tuple[int, float, int, Mapping[str, Any], Mapping[str, Any]]] = []
    for position, item in enumerate(rows):
        relation = str(item.get("relation") or "mentioned")
        if relation == "mentioned":
            mentioned_count += 1
        else:
            opened_count += 1
        entry = service.row_entry(config_dir, item)
        # A failed first fetch can contain status fields but no pieces. As
        # in view_row, its link is visible and its status is not.
        if not entry or not entry.get("pieces"):
            counts["link_only"] += 1
            continue
        summary = entry.get("summary")
        if not isinstance(summary, Mapping):
            continue
        state = str(summary.get("state") or "").lower()
        if state == "open":
            counts["open"] += 1
        elif state == "merged":
            counts["merged"] += 1
        elif state == "closed":
            counts["closed"] += 1
        if summary.get("draft"):
            counts["draft"] += 1
        if state != "open":
            continue
        ci_raw = entry.get("ci")
        ci_map = ci_raw if isinstance(ci_raw, Mapping) else None
        ci_status = str(ci_map.get("status") or "").lower() if ci_map is not None else ""
        ci_failed_count = _safe_nonneg_int(ci_map.get("failed")) if ci_map is not None else 0
        has_ci_fail = ci_status in {"failure", "failed", "error"} or ci_failed_count > 0

        lanes_raw = entry.get("lanes")
        has_findings = isinstance(lanes_raw, list) and any(
            isinstance(lane, Mapping) and lane.get("state") == rounds.STATE_FINDINGS_OPEN
            for lane in lanes_raw
        )

        priority = 0
        if has_ci_fail:
            counts["ci_failed"] += 1
            priority += 2
        if has_findings:
            counts["findings_open"] += 1
            priority += 1
        if priority > 0:
            counts["needs_attention"] += 1
            # Keep just the best five snapshots, even when every PR fails CI.
            # Earlier index order breaks ties exactly as the stable sort did,
            # and the unique position keeps comparisons away from the mappings.
            candidate = (priority, _safe_ts(item.get("last_at")), -position, item, entry)
            if len(scored) < _SUMMARY_ATTENTION_LIMIT:
                heapq.heappush(scored, candidate)
            else:
                heapq.heappushpop(scored, candidate)

    counts["opened"] = opened_count
    counts["mentioned"] = mentioned_count

    if counts["ci_failed"] > 0:
        cause: str | None = "ci_failed"
    elif counts["findings_open"] > 0:
        cause = "findings_open"
    elif counts["open"] > 0:
        cause = "open"
    else:
        cause = None

    compact_rows: list[CodeRequestRow] = []
    for _, _, _, item, entry in sorted(scored, reverse=True):
        raw = service.view_row(item, entry)
        payload = _row_payload(raw)
        payload.pop("evidence", None)
        raw_lanes = payload.get("lanes")
        if isinstance(raw_lanes, list):
            payload["lanes"] = [
                {"lane": lane.get("lane"), "state": lane.get("state")}
                for lane in raw_lanes
                if isinstance(lane, Mapping)
            ]
        compact_rows.append(CodeRequestRow(**payload))
    return opened_count, mentioned_count, counts, cause, compact_rows


def _listing_with_raw(
    config_dir: Path,
    session_id: str,
    *,
    include_tool_mentions: bool,
    scan_state: str,
    summary_only: bool = False,
) -> tuple[CodeRequestListing, list[Mapping[str, Any]]]:
    entry: Mapping[str, Any] = ledger.read_index(config_dir, session_id) or {}
    rows_raw = entry.get("rows")
    raw_items = [
        item
        for item in (rows_raw if isinstance(rows_raw, list) else [])
        if isinstance(item, Mapping)
    ]
    collapsed = 0
    try:
        collapsed = int(entry.get("tool_output_only") or 0)
    except (TypeError, ValueError):
        collapsed = 0
    truncated = bool(entry.get("tool_only_truncated"))
    raw_hints = entry.get("hints")
    hints = [dict(item) for item in raw_hints] if isinstance(raw_hints, list) else []
    if summary_only:
        with code_requests_cache.batch_dir_mtimes():
            opened_count, mentioned_count, counts, cause, compact_rows = _summarize_rows(
                config_dir, raw_items
            )
        listing = CodeRequestListing(
            session_id=session_id,
            revision=_revision(entry or None),
            rows=compact_rows,
            tool_output_only_count=collapsed,
            tool_output_truncated=truncated,
            hints=hints,
            cooling=code_requests_cache.cooling_map(),
            scan_state=scan_state,
            updated_at=float(entry.get("updated_at") or 0) if entry else None,
            summary_only=True,
            total_count=len(raw_items),
            opened_count=opened_count,
            mentioned_count=mentioned_count,
            counts=counts,
            attention_cause=cause,
        )
        return listing, raw_items
    merged = service.view_rows(config_dir, raw_items)
    rows = [CodeRequestRow(**(_row_payload(item))) for item in merged]
    if include_tool_mentions:
        cached = ledger.read_cache(config_dir, session_id)
        scan = cached.get("scan") if isinstance(cached, Mapping) else None
        tool_rows = scan.get("tool_only_rows") if isinstance(scan, Mapping) else None
        if isinstance(tool_rows, list):
            merged_tool = service.view_rows(
                config_dir, [item for item in tool_rows if isinstance(item, Mapping)]
            )
            rows.extend(CodeRequestRow(**(_row_payload(item))) for item in merged_tool)
    listing = CodeRequestListing(
        session_id=session_id,
        revision=_revision(entry or None),
        rows=rows,
        tool_output_only_count=collapsed,
        tool_output_truncated=truncated,
        hints=hints,
        cooling=code_requests_cache.cooling_map(),
        scan_state=scan_state,
        updated_at=float(entry.get("updated_at") or 0) if entry else None,
    )
    return listing, raw_items


def _listing(
    config_dir: Path,
    session_id: str,
    *,
    include_tool_mentions: bool,
    scan_state: str,
    summary_only: bool = False,
) -> CodeRequestListing:
    listing, _ = _listing_with_raw(
        config_dir,
        session_id,
        include_tool_mentions=include_tool_mentions,
        scan_state=scan_state,
        summary_only=summary_only,
    )
    return listing


def _scan_state(config_dir: Path, session_id: str) -> tuple[str, bool]:
    """``("ready"|"stale"|"refreshing"|"missing", needs_refresh)`` for one session.

    "Stale" is a comparison of the journal's stat against the cache's recorded signature:
    equal means the index describes the file as it is, anything else means a scan is owed.
    The two callers differ only in what they DO about it — the route starts a background
    scan, the refresh route runs one in the foreground.
    """
    session_dir = _session_dir(config_dir, session_id)
    journal = ledger.transcript_path(session_dir)
    try:
        stat = journal.stat()
    except OSError:
        return ("missing", False)
    cached = ledger.read_cache(config_dir, session_id)
    if isinstance(cached, Mapping) and ledger.sig_matches(cached.get("sig"), stat):
        return ("ready", False)
    key = (str(config_dir), session_id)
    task = _IN_FLIGHT.get(key)
    if task is not None and not task.done():
        return ("refreshing", False)
    return ("refreshing", True)


def _context_cwd(config_dir: Path, session_id: str, session_dir: Path) -> str:
    """The cwd a scan's host context is built from: the session's own, else its directory.

    The session's recorded cwd is where the operator was actually working, which is what
    makes a self-hosted forge URL resolvable through the checkout's remotes. A session
    that records none (deleted from the runtime registry and never woke) keeps the older
    behaviour deliberately rather than borrowing THIS PROCESS's cwd — a daemon's own
    directory is the one directory the session certainly was not working in.
    """
    return ledger.session_cwd(config_dir, session_id) or str(session_dir)


def _ensure_scan_task(
    config_dir: Path, session_dir: Path, session_id: str, *, force: bool
) -> asyncio.Task[bool] | None:
    """Return the active single-flight scan task for this session, starting one if idle."""
    global _SCAN_SEQ
    key = (str(config_dir), session_id)
    existing = _IN_FLIGHT.get(key)
    if existing is not None and not existing.done():
        return existing

    effective_force = force or _FORCE_WAITERS.get(key, 0) > 0

    async def _run() -> bool:
        try:
            cwd = await asyncio.to_thread(_context_cwd, config_dir, session_id, session_dir)
            context = await load_context_async(cwd)
            async with _scan_semaphore():
                await ledger.refresh_async(
                    config_dir, session_id, session_dir, context=context, force=effective_force
                )
            return True
        except Exception:  # noqa: BLE001 - a failed scan leaves the last answer standing
            logger.warning("code-request scan failed for %s", session_id, exc_info=True)
            return False
        finally:
            if _IN_FLIGHT.get(key) is asyncio.current_task():
                _IN_FLIGHT.pop(key, None)
                _IN_FLIGHT_FORCE.pop(key, None)
                _IN_FLIGHT_GEN.pop(key, None)

    try:
        task = asyncio.get_running_loop().create_task(_run(), name=f"code-requests:{session_id}")
    except RuntimeError:  # no running loop: nothing to schedule on, and that is fine
        logger.debug("no event loop to schedule a code-request scan on")
        return None
    _SCAN_SEQ += 1
    _IN_FLIGHT[key] = task
    _IN_FLIGHT_FORCE[key] = effective_force
    _IN_FLIGHT_GEN[key] = _SCAN_SEQ
    return task


def _start_scan(config_dir: Path, session_dir: Path, session_id: str, *, force: bool) -> None:
    """Start (or join) the single-flight background scan for one session. Never raises."""
    _ensure_scan_task(config_dir, session_dir, session_id, force=force)


def _poll_reads(app: Any, *, background: bool) -> SharedReads:
    """Share the two listing slots between background work and explicit reads.

    A burst of closed badges and their fetch plans walks thousands of entries.
    Running two such walks concurrently increases GIL contention even across
    different sessions. Admit one at a time and keep the second slot available
    for a user opening the drawer. Both still run off-loop on the existing pool.
    """
    name = "code_request_background_reads" if background else "code_request_drawer_reads"
    reads = getattr(app.state, name, None)
    if reads is None:
        reads = SharedReads(concurrency=1)
        setattr(app.state, name, reads)
    return reads


def _read_poll(
    loop: asyncio.AbstractEventLoop,
    config_dir: Path,
    session_id: str,
    include_tool_mentions: bool,
    summary_only: bool,
) -> tuple[dict[str, Any], list[Mapping[str, Any]]] | None:
    """One worker hop, including the potentially large wire projection."""
    if not _session_exists(config_dir, session_id):
        return None
    scan_state, needs_scan = _scan_state(config_dir, session_id)
    if needs_scan:
        # Dispatch repair before projecting the stale index. A corrupt field
        # can make every read fail until this scan replaces it. Only the loop
        # may start or join scan tasks, even though the poll runs on a worker.
        loop.call_soon_threadsafe(
            lambda: _start_scan(
                config_dir, _session_dir(config_dir, session_id), session_id, force=False
            )
        )
    listing, rows = _listing_with_raw(
        config_dir,
        session_id,
        include_tool_mentions=include_tool_mentions,
        scan_state=scan_state,
        summary_only=summary_only,
    )
    return listing.model_dump(), rows


@router.get(
    "/v1/desktop/sessions/{session_id}/code-requests",
    response_model=CRUDResponse[CodeRequestListing],
)
async def code_requests(
    session_id: SessionID,
    request: Request,
    include: str | None = Query(default=None),
    summary_only: bool = Query(default=False),
):
    """This conversation's code requests, from the derived index.

    A READ, and a cold one: no bridge, no runtime, no network. A journal that has moved
    since the last scan gets one background scan started and is answered from the last
    known rows with ``scan_state: "refreshing"`` — the client polls, and the next read is
    current. A session directory that does not exist is a 404: unlike a draft, there is
    no journal whose emptiness could make an empty list the honest answer.

    ``include=mentions_tool`` expands the refs the scan collapsed (those seen only in tool
    output). ``summary_only=1`` returns counts, ``attention_cause``, ``scan_state``, and
    compact top-attention rows (< 2 KB) for closed right-drawer badges; omitting it keeps
    the full response unchanged.
    """
    config_dir = _config_dir(request)
    app = request.app
    # A closed badge never includes the collapsed mentions. Share that read
    # independently of the drawer's include parameter, but never across apps,
    # sessions or differently shaped results. No completed payload is cached.
    expand = not summary_only and include == "mentions_tool"

    async def read() -> dict[str, Any] | None:
        result = await run_background(
            app,
            _read_poll,
            asyncio.get_running_loop(),
            config_dir,
            session_id,
            expand,
            summary_only,
        )
        if result is None:
            return None
        payload, raw_rows = result
        # Schedule once per read, not once per waiting client. The plan can reuse
        # these rows without rereading the ledger or delaying the HTTP response.
        _schedule_fetch_kick(app, config_dir, session_id, raw_rows)
        return payload

    payload = await _poll_reads(app, background=summary_only).run(
        (config_dir, session_id, expand), read
    )
    if payload is None:
        raise HTTPException(
            404,
            _wd.session_not_found(session_id=session_id).envelope(code="session_not_found"),
        )
    return reply(payload)


def _schedule_fetch_kick(
    app: Any, config_dir: Path, session_id: str, rows: list[Mapping[str, Any]]
) -> None:
    """Launch at most one detached background fetch-kick task per session."""
    if not rows:
        return
    key = (str(config_dir), session_id)
    existing = _FETCH_KICKS.get(key)
    if existing is not None and not existing.done():
        return

    async def _run() -> None:
        try:
            # Detached plans walk the same cache and share the badge slot.
            planned = await _poll_reads(app, background=True).run(
                ("plan", config_dir, session_id),
                lambda: run_background(app, service.plan, config_dir, session_id, rows),
            )
            if planned.refs:
                service.schedule_session_refresh(config_dir, session_id, rows)
        except Exception:  # noqa: BLE001 - a kick is an optimisation, never a fault
            logger.debug("could not schedule a code-request fetch refresh", exc_info=True)
        finally:
            if _FETCH_KICKS.get(key) is asyncio.current_task():
                _FETCH_KICKS.pop(key, None)

    try:
        _FETCH_KICKS[key] = asyncio.get_running_loop().create_task(
            _run(), name=f"code-requests-kick:{session_id}"
        )
    except RuntimeError:
        logger.debug("no event loop to schedule a code-request fetch kick on")


@router.post(
    "/v1/desktop/sessions/{session_id}/code-requests/refresh",
    response_model=CRUDResponse[CodeRequestRefreshReceipt],
    status_code=202,
)
async def code_requests_refresh(session_id: SessionID, body: RefreshBody, request: Request):
    """Rescan the transcript, queue a fetch of the rows' remote state, answer 202.

    TWO HALVES, and the receipt is honest about both: the transcript scan runs
    here (its result is what the next list shows), and the FETCH half — the
    operator's press is exactly the design's ``POST … refresh`` with
    ``force`` bypassing TTLs but never cooling — is scheduled as one background
    pass because this route's contract is that reads never block on the
    network. Rows without a fetchable host or without a working login stay
    link-only, and the list says so per row.
    """
    config_dir = _config_dir(request)
    if not await asyncio.to_thread(_session_exists, config_dir, session_id):
        raise HTTPException(
            404,
            _wd.session_not_found(session_id=session_id).envelope(code="session_not_found"),
        )
    session_dir = _session_dir(config_dir, session_id)
    started_at = time.time()
    key = (str(config_dir), session_id)
    arrival_seq = _SCAN_SEQ
    try:
        task: asyncio.Task[Any] | None = None
        if body.force:
            _FORCE_WAITERS[key] = _FORCE_WAITERS.get(key, 0) + 1
        try:
            while True:
                existing = _IN_FLIGHT.get(key)
                if existing is not None and not existing.done():
                    started_after_arrival = _IN_FLIGHT_GEN.get(key, 0) > arrival_seq
                    force_ok = (not body.force) or _IN_FLIGHT_FORCE.get(key, False)
                    if started_after_arrival and force_ok:
                        # Coalesce onto a compatible next-generation scan that
                        # started after this POST arrived.
                        task = existing
                        break
                    # Drain any pre-arrival or non-force scan before launching ours
                    # so two scans never overlap and fresh appends are never missed.
                    await asyncio.shield(existing)
                    continue
                task = _ensure_scan_task(config_dir, session_dir, session_id, force=body.force)
                break
        finally:
            if body.force:
                remaining = _FORCE_WAITERS.get(key, 0) - 1
                if remaining > 0:
                    _FORCE_WAITERS[key] = remaining
                else:
                    _FORCE_WAITERS.pop(key, None)
        if task is None:
            scanned = False
        else:
            result = await asyncio.shield(task)
            scanned = bool(result) if isinstance(result, bool) else True
    except Exception:  # noqa: BLE001 - the receipt reports the attempt, never a traceback
        logger.warning("code-request refresh failed for %s", session_id, exc_info=True)
        scanned = False
    queued = False
    if scanned:
        entry = await asyncio.to_thread(ledger.read_index, config_dir, session_id)
        rows = entry.get("rows") if isinstance(entry, Mapping) else None
        if isinstance(rows, list) and rows:
            queued = service.schedule_session_refresh(
                config_dir,
                session_id,
                rows,
                keys=[key for key in body.keys if key] or None,
                force=body.force,
            )
    receipt = CodeRequestRefreshReceipt(
        session_id=session_id,
        accepted=scanned,
        keys=list(body.keys),
        force=body.force,
        note=(
            "Rescanned the session's transcript and queued a refresh of its code "
            "requests' state, comments and CI. Rows without a fetchable host or a "
            "working login stay link-only."
            if queued
            else "Rescanned the session's transcript. Nothing was queued for fetching "
            "(no tracked rows, or a fetch pass is already running)."
        ),
    )
    listed = f"{time.time() - started_at:.3f}s"
    logger.debug("code-request refresh for %s took %s", session_id, listed)
    return reply(receipt.model_dump())
