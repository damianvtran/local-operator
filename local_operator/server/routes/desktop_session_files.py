"""The per-session file index: what files did this conversation (and its subagents) produce?

Two routes:

- ``GET  /v1/desktop/sessions/{session_id}/files`` - the paged, filtered, sorted list.
- ``POST /v1/desktop/sessions/{session_id}/files/{file_id}/materialise`` - copy a digest-only
  artifact (a generated image or video, which has NO filesystem path) to a real file under the
  session's scratchpad, so "open", "reveal" and "copy path" have something to act on.

WHY THIS IS A BACKEND ROUTE. The renderer used to derive the list by scanning transcript text
for path-shaped strings, which can never see a generated image (the tool result carries a
content-addressed digest, not a path), stops after a fixed number of messages, and loses
anything compaction blanked. The authoritative inventory is derived from the journal by
``session_files`` and cached outside the session directory, exactly as ``code_requests`` does
for pull requests - and this module copies that route's stance:

* **No session bridge.** The index is read from the journal on disk, so a cold session answers
  as fast as a live one and a read never starts, wakes or attaches a runtime. Admission is the
  door's own rule (``DesktopSessions.files_target``): the same 404 for an unknown id, the same
  409 for a silent peer; a registered DRAFT answers an empty ``ready`` page (like ``find`` and
  ``history``, not a 404) and a PEER's conversation answers ``state: "unsupported"`` with no
  rows, because its journal is not on this disk. A capable backend remains authoritative;
  the renderer must not splice client-scan rows into an unsupported or partial answer.
* **GET never blocks past a budget.** A cold scan of a 300 MB journal runs in a worker thread;
  the request waits ~1.5 s, then answers ``state: "building"`` with the rows found so far
  while a single-flight background task finishes the scan (resumable across restarts - the
  cache stores the byte offset). The client re-polls.
* **Absolute paths on the wire.** The route is bearer-gated and the renderer already holds
  absolute paths from its transcript; a mesh or phone surface must NOT reuse this route's
  projection - it calls the service with ``display=True``.

A third, independent route lives here because it shares this module's stance (journal on
disk, no bridge, same admission): ``GET /v1/desktop/sessions/{session_id}/user-attachments``,
the files and pictures the PERSON attached (``session/user_attachments.py``), gated by its own
key ``features.session_attachments``.

Capability: ``features.session_files == 1`` (``server/features.py``). Absent means the surface
does not exist; the renderer keeps its own scan and must not call the route.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi import Query, Request

from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_session_files import (
    FilesListing,
    MaterialiseReceipt,
    UserAttachmentsListing,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import errors, host, reply
from local_operator.server.utils import remote_session_files
from local_operator.server.utils.executors import run_background
from local_operator.session import compression, user_attachments
from local_operator.session_files import ledger, service
from local_operator.session_files.family import family_for

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Desktop session files"], dependencies=[Depends(require_desktop)])

#: The session-id shape every desktop session route declares, so a malformed handle is refused
#: by FastAPI (422) before any handler runs.
SessionID = Annotated[str, PathParam(pattern=r"^[a-f0-9]{12}$")]
FileID = Annotated[str, PathParam(pattern=r"^[a-f0-9]{16}$")]
#: The attachment store's digest shape (``attachments._DIGEST_CHARS``); the traversal gate.
AttachmentDigest = Annotated[str, PathParam(pattern=r"^[a-f0-9]{32}$")]

#: In-flight background completions, keyed ``(config_dir, session_id, scope)``. Single-flight:
#: a 1 s client poll that arrives while a scan runs joins it rather than queueing another. The
#: strong reference is the point - a bare ``create_task`` can be collected mid-flight.
_IN_FLIGHT: dict[tuple[str, str, str], "asyncio.Task[Any]"] = {}


def _config_dir(request: Request) -> Path:
    return Path(request.app.state.config_manager.config_dir)


def _bad_filter(field: str, value: str) -> HTTPException:
    return HTTPException(
        422,
        _wd.session_files_bad_filter(field=field, value=value).envelope(
            code="session_files_bad_filter"
        ),
    )


async def _family(
    config_dir: Path,
    session_id: str,
    directory: Path,
    *,
    scope: str = "family",
    budget_s: float | None = None,
) -> tuple[service.Family, ledger.Snapshot | None]:
    # ONE definition, shared with the relay's ``net_session_files`` (remote files C3).
    return await family_for(config_dir, session_id, directory, scope=scope, budget_s=budget_s)


def _kick(
    config_dir: Path,
    session_id: str,
    scope: str,
    family: service.Family,
    executors: Any = None,
) -> None:
    """Finish a ``building`` scan in the background, once per (session, scope)."""
    key = (str(config_dir), session_id, scope)
    running = _IN_FLIGHT.get(key)
    if running is not None and not running.done():
        return

    async def _run() -> None:
        try:
            await run_background(
                executors,
                service.complete_in_background,
                config_dir,
                family,
                scope,
                home=str(Path.home()),
                deny=service.make_deny(config_dir),
            )
        except Exception:  # noqa: BLE001 - a background completion is an optimisation
            logger.debug("session-files background scan failed", exc_info=True)
        finally:
            _IN_FLIGHT.pop(key, None)

    _IN_FLIGHT[key] = asyncio.create_task(_run())


@router.get(
    "/v1/desktop/sessions/{session_id}/files",
    response_model=CRUDResponse[FilesListing],
)
async def list_session_files(
    session_id: SessionID,
    request: Request,
    scope: str = Query(default="family"),
    kind: str | None = Query(default=None, max_length=256),
    origin: str | None = Query(default=None, max_length=256),
    highlighted: bool | None = Query(default=None),
    q: str = Query(default="", max_length=service.MAX_QUERY_CHARS),
    sort: str = Query(default="recent"),
    order: str | None = Query(default=None),
    limit: int = Query(default=service.DEFAULT_LIMIT, ge=1, le=service.MAX_LIMIT),
    cursor: str | None = Query(default=None, max_length=512),
):
    """The files this conversation produced, newest first by default.

    ``scope=family`` (default) includes the conversation's subagents (depth <= 3, <= 64
    children, each PROVEN to be this conversation's by its roster); ``scope=self`` is the
    conversation alone. ``kind``/``origin`` are comma lists; ``highlighted=1`` keeps the files
    the turn-summary "Highlights" flagged; ``q`` is a case-folded substring over name and
    display path. ``sort`` is one of ``recent|name|kind|modified|created|size`` and ``order``
    ``asc|desc`` (default per sort). ``cursor`` is the opaque ``next_cursor`` of the previous
    page; a cursor from another query is 422 ``session_files_bad_cursor`` and one from an
    older revision restarts at the top with ``cursor_reset: true``.

    ``state``: ``ready`` (complete), ``building`` (partial; poll again), ``unsupported`` (a
    peer's conversation). Unknown id: 404. A silent peer might hold the id: 409, as on every
    other desktop read.
    """
    if scope not in service.SCOPES:
        raise _bad_filter("scope", scope)
    if sort not in service.SORTS:
        raise _bad_filter("sort", sort)
    if order is not None and order not in service.ORDERS:
        raise _bad_filter("order", order)
    try:
        query = service.Query(
            scope=scope,
            kinds=service.parse_csv(kind),
            origins=service.parse_csv(origin, vocabulary=service.ORIGINS),
            highlighted=highlighted,
            q=q.strip(),
            sort=sort,
            order=order,
            limit=limit,
            cursor=cursor or None,
        )
    except service.InvalidFilter as error:
        field = "origin" if origin and str(error) in origin.lower() else "kind"
        raise _bad_filter(field, str(error)) from None

    config_dir = _config_dir(request)
    async with errors(request):
        kind_of_target, directory = await host(request).files_target(session_id)
    if kind_of_target == "peer":
        # The OWNER answers its own index (remote files parity §2); this device adds
        # ``remote``/``origin_device`` from its catalogue row, never from the owner.
        async with errors(request):
            answer = await remote_session_files.listing(
                config_dir,
                session_id,
                index="files",
                query={
                    "scope": query.scope,
                    "kinds": sorted(query.kinds),
                    "origins": sorted(query.origins),
                    "highlighted": query.highlighted,
                    "q": query.q,
                    "sort": query.sort,
                    "order": query.order,
                    "limit": query.limit,
                    "cursor": query.cursor,
                },
                empty=service.empty_listing(query),
            )
        return reply(answer)
    if directory is None:
        return reply(service.empty_listing(query))

    deadline = time.monotonic() + service.DEFAULT_BUDGET_S
    family, discovery = await _family(
        config_dir,
        session_id,
        directory,
        scope=query.scope,
        budget_s=max(0.0, deadline - time.monotonic()),
    )
    try:
        answer = await asyncio.to_thread(
            service.list_files,
            config_dir,
            family,
            query,
            budget_s=max(0.0, deadline - time.monotonic()),
            # A second parent pass can discover a legacy roster beyond the first slice.
            # Only the generation used to discover THIS family may certify it as ready.
            expected_parent_revision=(
                (discovery.revision if discovery else 0) if query.scope == "family" else None
            ),
        )
    except service.InvalidCursor:
        raise HTTPException(
            422,
            _wd.session_files_bad_cursor().envelope(code="session_files_bad_cursor"),
        ) from None
    if answer["state"] == "building":
        _kick(config_dir, session_id, query.scope, family, request.app)
    return reply(answer)


@router.post(
    "/v1/desktop/sessions/{session_id}/files/{file_id}/materialise",
    response_model=CRUDResponse[MaterialiseReceipt],
)
async def materialise_session_file(session_id: SessionID, file_id: FileID, request: Request):
    """Copy one digest-only artifact to ``<session scratchpad>/generated/<name>``.

    POST only and session-confined: the destination is built server-side from the URL
    session's own scratchpad and a sanitised name; the client names a ROW, never a path. A
    row that already has a filesystem path answers 409 ``session_files_not_an_artifact``; an
    id that is not in this conversation's family answers 404 ``session_files_file_not_found``;
    a store entry that was pruned answers 410 ``session_files_artifact_missing``.
    A hostile/moved destination or unavailable no-follow directory operations answers
    409 ``session_files_unsafe_destination`` (never a pathname-based fallback).
    Idempotent: an identical existing copy is reused (``created: false``).
    """
    config_dir = _config_dir(request)
    async with errors(request):
        kind_of_target, directory = await host(request).files_target(session_id)
    if kind_of_target != "local" or directory is None:
        # A draft has no journal to hold a file; a peer's artifact bytes are on the peer.
        raise HTTPException(
            404,
            _wd.session_files_file_not_found().envelope(code="session_files_file_not_found"),
        )
    family, _ = await _family(config_dir, session_id, directory)
    try:
        receipt = await asyncio.to_thread(service.materialise, config_dir, family, file_id)
    except service.MaterialiseError as error:
        status, message = _MATERIALISE_REFUSALS.get(
            error.code, (500, _wd.session_files_materialise_failed(reason=str(error)))
        )
        if error.code == "materialise_failed":
            message = _wd.session_files_materialise_failed(reason=str(error))
        raise HTTPException(status, message.envelope(code=f"session_files_{error.code}")) from None
    return reply(receipt)


_MATERIALISE_REFUSALS = {
    "file_not_found": (404, _wd.session_files_file_not_found()),
    "not_an_artifact": (409, _wd.session_files_not_an_artifact()),
    "artifact_missing": (410, _wd.session_files_artifact_missing()),
    "unsafe_destination": (409, _wd.session_files_materialise_failed(reason="unsafe destination")),
}


@router.get(
    "/v1/desktop/sessions/{session_id}/user-attachments",
    response_model=CRUDResponse[UserAttachmentsListing],
)
async def list_user_attachments(session_id: SessionID, request: Request):
    """Every document and picture the user attached to this conversation, oldest first.

    WHY A ROUTE: the renderer pages history lazily from the newest row, so an attachment from
    the first turn of a long conversation is not in memory when the canvas opens; only the
    journal has the complete list. Metadata only - bytes stay on ``…/attachments/{digest}``.

    Same admission as the file index (``files_target``): unknown id 404, silent peer 409; a
    DRAFT has no journal and answers an empty ``ready`` list; a PEER's conversation answers
    ``state: "unsupported"``. An archive this host cannot decode answers
    ``state: "unavailable"`` (never an empty ``ready``, which would read as "nothing
    attached"). No ``scope``: a subagent's inputs were written by its parent, not the person.

    Capability: ``features.session_attachments == 1``.
    """
    async with errors(request):
        kind_of_target, directory = await host(request).files_target(session_id)
    if kind_of_target == "peer":
        async with errors(request):
            answer = await remote_session_files.listing(
                _config_dir(request),
                session_id,
                index="user_attachments",
                query={},
                empty={"items": [], "truncated": False},
            )
        return reply(UserAttachmentsListing(**answer))
    if directory is None:
        return reply(UserAttachmentsListing())
    try:
        listing = await run_background(
            request.app,
            user_attachments.list_user_attachments,
            directory,
            deny=service.make_deny(_config_dir(request)),
        )
    except compression.ArchiveError:
        logger.info("user-attachments: undecodable archive for %s", session_id, exc_info=True)
        return reply(UserAttachmentsListing(state="unavailable"))
    return reply(UserAttachmentsListing(state="ready", **listing))


@router.post(
    "/v1/desktop/sessions/{session_id}/user-attachments/{digest}/materialise",
    response_model=CRUDResponse[MaterialiseReceipt],
)
async def materialise_user_attachment(
    session_id: SessionID, digest: AttachmentDigest, request: Request
):
    """Copy one user attachment's RETAINED bytes to ``<session scratchpad>/generated/<name>``.

    WHY: a pasted screenshot has no path at all, and a document whose origin was moved has
    only ``<store>/<digest>.bin`` - a name no OS app opens. "Open", "reveal" and "copy path"
    need a real, correctly named file, which is exactly what the file index's materialise
    gives an artifact; this is the same copy (``service.materialise_bytes``: pinned no-follow
    directory fds, sanitised name with a MIME-derived extension, idempotent, never
    overwrites) over a different membership rule. NOT a byte transport: the response is a
    path, and the bytes stay on the existing digest route.

    MEMBERSHIP: the digest must be one the person attached to THIS conversation
    (:func:`user_attachments.find_user_attachment`); the shared store means a bare digest
    proves nothing. 404 otherwise (and for a draft or a peer, whose journal is not here, and
    for a listed attachment with ``materialisable: false`` - a sensitive path or name); 410
    when the store copy is gone; 409 for an unsafe destination. Capability:
    ``features.session_attachments``.
    """
    async with errors(request):
        kind_of_target, directory = await host(request).files_target(session_id)
    not_found = HTTPException(
        404, _wd.session_files_file_not_found().envelope(code="session_files_file_not_found")
    )
    if kind_of_target != "local" or directory is None:
        raise not_found
    deny = service.make_deny(_config_dir(request))

    def run() -> dict[str, Any]:
        from local_operator.scratchpad import scratchpad_root
        from local_operator.session.attachments import store_for_transcript_dir

        item = user_attachments.find_user_attachment(directory, digest, deny=deny)
        if item is None:
            raise service.MaterialiseError("file_not_found")
        # SENSITIVE-PATH GATE, before any byte is read (PR #3042 QA round 3, Q1). The file
        # index never lists a denied path, so its own materialise answers 404
        # ``session_files_file_not_found`` for one; this route LISTS a denied attachment (the
        # person chose it) with ``materialisable: false`` and refuses it with that same
        # envelope, so a client handles both routes' denials identically and nothing is
        # written. Judged on the ORIGINAL path and name, never only the sanitised copy name.
        if not item.get("materialisable", True):
            raise service.MaterialiseError("file_not_found")
        blob = store_for_transcript_dir(directory).get_bytes(digest)
        if blob is None:
            raise service.MaterialiseError("artifact_missing")
        data, stored_mime = blob
        if scratchpad_root(directory) is None:
            raise service.MaterialiseError("materialise_failed", "session has no scratchpad")
        name = service.sanitise_name(
            item.get("filename"), digest, item.get("mime_type") or stored_mime
        )
        return service.materialise_bytes(directory, name, digest, data)

    try:
        receipt = await asyncio.to_thread(run)
    except service.MaterialiseError as error:
        status, message = _MATERIALISE_REFUSALS.get(
            error.code, (500, _wd.session_files_materialise_failed(reason=str(error)))
        )
        if error.code == "materialise_failed":
            message = _wd.session_files_materialise_failed(reason=str(error))
        raise HTTPException(status, message.envelope(code=f"session_files_{error.code}")) from None
    except compression.ArchiveError:
        raise not_found from None
    return reply(receipt)


def _remote_only(kind_of_target: str) -> None:
    """The content and download routes serve PEER rows only (remote files parity §3).

    A local row already has a path (or ``materialise``), so a local id answers the same
    404 an unknown row does.
    """
    if kind_of_target != "peer":
        raise HTTPException(
            404,
            _wd.session_files_file_not_found().envelope(code="session_files_file_not_found"),
        )


@router.get("/v1/desktop/sessions/{session_id}/files/{file_id}/content")
async def remote_file_content(session_id: SessionID, file_id: FileID, request: Request):
    """The bytes of one row of a PEER's conversation, streamed, with ``Range`` (206).

    The owner names the row (``net_session_files`` phase ``row``) and its pull source;
    the bytes come through the transcript attachments' fetch-on-miss and land in the
    bounded remote cache, so statuses are that family's: 200/206; 504
    ``attachment_owner_unreachable`` / ``attachment_fetch_pending`` (retryable); 409
    ``session_files_remote_unreadable`` (``params.reason``), ``attachment_peer_outdated``
    or ``attachment_on_peer`` (permanent); 404 for an unknown row or a local session.
    Passive types are served as themselves; anything else as opaque bytes, with
    ``nosniff`` and a sandbox CSP.
    """
    async with errors(request):
        kind_of_target, _directory = await host(request).files_target(session_id)
    _remote_only(kind_of_target)
    async with errors(request):
        return await remote_session_files.content(
            _config_dir(request), session_id, file_id, request.headers.get("range")
        )


@router.post("/v1/desktop/sessions/{session_id}/files/{file_id}/download")
async def remote_file_download(session_id: SessionID, file_id: FileID, request: Request):
    """Land one row of a PEER's conversation on THIS device; the receipt names the path.

    Destination: ``~/Downloads`` when it is a folder, else ``<config>/downloads``.
    Never overwrites: a same-bytes file is reused (``created: false``), a different one
    moves the landing to ``name (1).ext`` … ``name (99).ext``. The copy is verified
    against the content address before it is published (a no-replace link), so a
    mismatch lands nothing (409 ``session_files_download_mismatch``). A credential-
    shaped name is 409 ``session_files_sensitive_name``. Fetch statuses are the content
    route's; a re-POST while the fetch is pending joins it. Receipt: ``{path, name,
    bytes, sha256, created, origin_device}``.
    """
    async with errors(request):
        kind_of_target, _directory = await host(request).files_target(session_id)
    _remote_only(kind_of_target)
    async with errors(request):
        receipt = await remote_session_files.download(_config_dir(request), session_id, file_id)
    return reply(receipt)
