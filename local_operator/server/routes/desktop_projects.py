"""``/v1/desktop/projects*`` — the desktop CRUD, links and milestones surface.

Nine + two + one + one routes over the project store (:mod:`local_operator.projects`;
request-update is the one that also dials — see below):

- ``GET    /v1/desktop/projects``                        — the listing (summaries)
- ``GET    /v1/desktop/projects/search``                 — ranked soft matches (``q``, ``limit``)
- ``GET    /v1/desktop/projects/timeline``               — one milestones document
- ``POST   /v1/desktop/projects``                        — create
- ``GET    /v1/desktop/projects/{key}``                  — one project + its links
- ``PATCH  /v1/desktop/projects/{key}``                  — partial edit
- ``DELETE /v1/desktop/projects/{key}``                  — confirm-by-name delete
- ``POST   /v1/desktop/projects/{key}/links``            — link one session
- ``DELETE /v1/desktop/projects/{key}/links/{sid}``      — unlink one session
- ``POST   /v1/desktop/projects/{key}/milestones``       — add-or-update one
- ``DELETE /v1/desktop/projects/{key}/milestones/{name}``— remove one
- ``POST   /v1/desktop/projects/{key}/request-update``   — ask the linked sessions for an update
- ``GET    /v1/desktop/sessions/{sid}/projects``         — the projects one session is linked to

The last is the reverse lookup the chat view's linked-projects tab reads. It
lives HERE, not in ``desktop_sessions``, because it is a projects read (same
registry adapter, same row serializer, same order) that merely sits under a
session path; no ``/v1/desktop/sessions/{id}/...`` route elsewhere claims the
``projects`` segment, so the mount order does not shadow it.

**The store is the only writer.** Every route calls the same
:class:`~local_operator.projects.ProjectRegistry` methods the ``project`` tool
calls, so the two surfaces cannot validate differently, and the composed view
(``{project, links}``) comes from the same ``build_project_view`` the tool's
``show`` renders — no second derivation of "what are the linked sessions
doing".

**Two derived reads.** ``search`` ranks over the rows with the ONE ranking
model (:mod:`local_operator.projects_search`) — soft match, per-field weights
(name/title > description > updates), a deterministic total order; ``timeline``
answers the Timeline view's whole document (every row's milestones, statuses
derived) so the client stops fanning out one ``projects.get`` per row. Both
static paths are declared BEFORE ``/v1/desktop/projects/{key}`` — FastAPI
matches in declaration order, and a ``{key}`` route declared first would
swallow them; the sessions search route carries the same load-bearing note.

**Key resolution.** ``{key}`` is an exact project id first, then a
case-insensitive name. Ids are ``uuid4().hex`` and names are grammar-limited,
so a collision would require a project literally named as another's hex id;
the id arm wins and is documented here rather than left to chance.

**No receipts journal.** Unlike the session routes, these mutations carry no
``request_id``: a retried ``POST`` cannot duplicate a project because the name
must be free (409), and ``PATCH``/``DELETE`` converge on the same state. The
create body is the design's frozen contract for the UI repo (§4.1).

**Status codes.** 404 unknown key; 409 a free-name conflict or a row written by
a newer build (the write guard); 422 a body or value the store refuses (the
same sentence the tool receives, via ``projects.readable_error``), with
``project_done_incomplete`` (plus the ``incomplete`` milestone names) for the
one refusal that has a deliberate way through — ``PATCH`` with ``status: done``
over open milestones, resent with ``force_done: true``; 503 the store lock
timed out, which is retryable.

**One route talks to other sessions.** ``POST .../{key}/request-update`` is the
single exception to the rule below: it hands each linked session one check-in
through the shared peer-send core (:mod:`local_operator.server.request_update`)
and answers only after every dial has settled, so the sends complete even if the
UI closes. It mutates no session directory — the receive side owns that — and
every other route here still talks to no session: their linked-session rows are
read from files, exactly as the tool's view is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ValidationError

from local_operator.atomic_files import is_link
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.notifications.items import (
    invalidate_shared_project_registry,
    shared_project_registry,
)
from local_operator.projects import (
    MilestoneEdit,
    PageCounts,
    Project,
    ProjectDoneGateError,
    ProjectEdit,
    ProjectNameConflictError,
    ProjectRegistry,
    ProjectRegistryLockTimeout,
    ProjectSchemaGuardError,
    TemporarySessionError,
    build_project_view,
    closed_with_open_milestones,
    display_name,
    read_project_attachment,
    readable_error,
    scan_runtime_states,
    stale_after_s,
)
from local_operator.projects_search import search_projects
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_projects import (
    STATUS_RANK,
    LinkMutation,
    MilestoneMutation,
    ProjectCreate,
    ProjectDelete,
    ProjectDeleted,
    ProjectDetail,
    ProjectList,
    ProjectPatch,
    ProjectSearchHit,
    ProjectSearchResults,
    ProjectSummary,
    ProjectTimeline,
    ProjectView,
    SessionProjects,
    linked_session_view,
    project_patched,
    project_summary,
    project_timeline_entry,
    project_view,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.request_update import request_updates

# The session-id path alias is SHARED with the catalogue routes rather than
# copied: one pattern (twelve lowercase hex, ``projects._SESSION_ID_RE``), so a
# malformed or traversal-shaped id is a 422 before any handler runs, and the
# two routes cannot drift apart on what a session id is.
from local_operator.server.routes.desktop_catalogues import SessionID
from local_operator.server.routes.desktop_sessions import errors, reply
from local_operator.server.utils.executors import run_interactive

router = APIRouter(tags=["Desktop projects"], dependencies=[Depends(require_desktop)])


def _registry(request: Request) -> ProjectRegistry:
    """Reuse the process-wide warmed ``SharedProjectRegistry`` for ``config_dir``.

    Stat-validates ``projects/`` (including per-file stat signatures for
    in-place edits) before returning the underlying ``ProjectRegistry``, so
    unchanged rows hit its stat-keyed ``_row_cache`` with zero fresh
    ``ProjectRegistry`` constructions and zero redundant JSON parses, while
    external CLI/TUI writes are visible immediately and absent directories
    create nothing.
    """
    return shared_project_registry(request.app.state.config_manager.config_dir).registry_for_read()


def _project_for_read(request: Request, key: str) -> tuple[ProjectRegistry, Project | None]:
    """Resolve one full project via ``SharedProjectRegistry.project_for_read``."""
    return shared_project_registry(request.app.state.config_manager.config_dir).project_for_read(
        key
    )


def _reply_json_bytes(payload: Any) -> bytes:
    """Serialize a ``CRUDResponse`` off-loop so MainThread skips Pydantic dumping."""
    return reply(payload).model_dump_json().encode("utf-8")


def _invalidate_shared(request: Request) -> None:
    """Mark the shared project registry dirty after a mutation route writes disk."""
    invalidate_shared_project_registry(request.app.state.config_manager.config_dir)


def _window(registry: ProjectRegistry) -> float:
    """The configured staleness window for this request's config root.

    Resolved ONCE per handler and passed to every ``project_summary``/
    ``project_view`` call there, so every row of one payload is measured
    against the same boundary ("server-computed once").
    """
    return stale_after_s(registry.config_dir)


def _find(registry: ProjectRegistry, key: str) -> Project | None:
    """Resolve a route key: exact id first, then a case-insensitive name."""
    try:
        return registry.get_project(key)
    except (KeyError, ValueError):
        # Not an existing row id — either the id is unknown or the key is not
        # id-shaped at all. Either way the name arm is the only one left.
        return registry.get_project_by_name(key)


def _not_found(registry: ProjectRegistry, key: str) -> HTTPException:
    """The 404, with up to two prefix-matches of what was typed as a remedy.

    "try /project list" tells a user nothing about a typo; naming the nearest
    names is the difference between a dead end and a fix. Only offered when
    something actually shares a leading fragment, because an unrelated list
    would be noise.
    """
    prefix = key.strip().casefold()[:4]
    near = (
        [
            project.name
            for project in registry.list_projects()
            if prefix and project.name.casefold().startswith(prefix)
        ][:2]
        if prefix
        else []
    )
    names = f" — closest: {', '.join(near)}" if near else ""
    return HTTPException(
        404,
        _wd.project_not_found(key=repr(key), names=names).envelope(code="project_not_found"),
    )


def _refusal(exc: Exception, key: str) -> HTTPException:
    """Map one store refusal to the response the client can act on."""
    if isinstance(exc, TemporarySessionError):
        # A temporary chat cannot be linked until it is kept (UI remedy: Keep
        # and link). The keyed sentence, not the model-facing exception text.
        return HTTPException(
            409,
            _wd.session_temporary(session_id=exc.session_id).envelope(code="session_temporary"),
        )
    if isinstance(exc, ProjectNameConflictError):
        # The name is taken (case-insensitive): a STATE conflict, not a
        # malformed value — the client's move is to pick another name or open
        # the existing project, which 409 (with a machine code) says and 422
        # does not.
        return HTTPException(
            409, _wd.desktop_refusal(error=str(exc)).envelope(code="project_name_exists")
        )
    if isinstance(exc, ProjectSchemaGuardError):
        # The row EXISTS and is readable; this build is too old to rewrite it.
        # 409, not 404 (the operator can see it) and not 422 (nothing about the
        # request is malformed): the state of the target is what refuses.
        return HTTPException(
            409, _wd.desktop_refusal(error=str(exc)).envelope(code="project_schema_newer")
        )
    if isinstance(exc, ProjectRegistryLockTimeout):
        # Contention is transient; the client retries.
        return HTTPException(
            503, _wd.desktop_refusal(error=str(exc)).envelope(code="project_store_busy")
        )
    if isinstance(exc, ProjectDoneGateError):
        # Still 422 (the request is well-formed; it asks for a state the plan's
        # milestones contradict), but with its OWN machine code: the remedy is
        # a deliberate choice — complete the milestones or resend with
        # `force_done: true` — which a client can only offer if it can tell this
        # refusal from a malformed value. `message` is the store's exact
        # sentence; `incomplete` names what the confirm dialog should list.
        # This mapping is shared with the create routes: they would emit the
        # same code if create ever carried milestones (it cannot today).
        return HTTPException(
            422,
            _wd.desktop_refusal(error=readable_error(exc)).envelope(code="project_done_incomplete")
            | {"incomplete": list(exc.incomplete)},
        )
    return HTTPException(
        422, _wd.desktop_refusal(error=readable_error(exc)).envelope(code="project_invalid")
    )


def _live_counts(registry: ProjectRegistry, projects: list[Project]) -> dict[str, int]:
    """Live-session counts for a batch of projects, from ONE runtime scan."""
    if not projects:
        return {}
    states = scan_runtime_states(registry.config_dir)
    return {
        project.id: sum(1 for sid in project.sessions if states.get(sid, {}).get("state") == "live")
        for project in projects
    }


def _page_fields(registry: ProjectRegistry, counts: PageCounts | None = None) -> dict[str, Any]:
    """The page declaration every listing-shaped answer carries (M1).

    ONE reading of the registry's counts, so the listing, its search sibling and
    the timeline cannot describe one store three ways. The numbers come from the
    SAME snapshot the rows did (``page_counts`` is replaced whole by every load):
    ``total_rows`` is the addressable set, ``loaded_rows`` what this answer
    could see, and ``truncated`` says rows are beyond the page. A row past the
    page is still addressable — ``GET /v1/desktop/projects/{key}`` resolves
    through the disk-backed by-id/by-name lookups.
    """
    page = registry.page_counts if counts is None else counts
    return {
        "total_rows": page.total_rows,
        "loaded_rows": page.loaded,
        "truncated": page.truncated,
    }


def _listing_order(rows: list[Project]) -> list[Project]:
    """The listing's own order — status rank, then newest first.

    ONE expression for the listing and its derived siblings: the search
    route's empty-query pass-through and the timeline document both answer in
    "the listing's own order, untouched", so they must not grow a second sort
    that could drift from it.
    """
    return sorted(
        rows, key=lambda project: (STATUS_RANK.get(project.status, 99), -project.updated_at)
    )


@router.get("/v1/desktop/projects", response_model=CRUDResponse)
async def projects(request: Request) -> Response:
    async with errors(request):

        def read() -> bytes:
            registry = _registry(request)
            listed = _listing_order(registry.list_projects())
            live = _live_counts(registry, listed)
            window = _window(registry)
            rows = [
                project_summary(project, live_sessions=live.get(project.id, 0), window=window)
                for project in listed
            ]
            return _reply_json_bytes(ProjectList(projects=rows, **_page_fields(registry)))

        encoded = await run_interactive(request.app, read)
        return Response(content=encoded, media_type="application/json")


@router.get("/v1/desktop/sessions/{session_id}/projects", response_model=CRUDResponse)
async def session_projects(session_id: SessionID, request: Request) -> CRUDResponse[Any]:
    """The projects this session is linked to, as listing rows in listing order.

    Membership is either list (``sessions`` or ``coordination_sessions``) —
    ``projects_for_session``'s reading, the same set the TUI's ◆ marker and a
    nameless ``/project show`` use — so a chat that only FILED a project still
    sees it. The registry sorts that set by name; it is re-sorted here with
    ``_listing_order`` so the tab and the sidebar board agree on order.

    NOT page-scoped, unlike the board: the operator's contract for the chat
    tab is ANY linked project, and a dormant row a chat filed long ago is the
    one the recency page drops first (QA round 1, Q1). When the page is
    truncated the off-page rows linked to this session are read from disk
    (``projects_linked_off_page``, a substring-prefiltered scan, off the event
    loop like every read here) and merged before ordering. The page fields are
    still declared so a client can see the store was paged; ``projects`` is
    complete either way.

    An unknown or never-linked id answers 200 with ``projects: []``: the store
    keeps no session index to 404 against, and "this chat has no projects" is
    the truthful answer for both. Gated by the ``projects_by_session``
    capability.
    """
    async with errors(request):

        def read() -> SessionProjects:
            registry = _registry(request)
            on_page = registry.projects_for_session(session_id)
            counts = registry.page_counts
            if counts.truncated:
                seen = {project.id for project in on_page}
                on_page += [
                    project
                    for project in registry.projects_linked_off_page(session_id)
                    if project.id not in seen
                ]
            linked = _listing_order(on_page)
            live = _live_counts(registry, linked)
            window = _window(registry)
            rows = [
                project_summary(project, live_sessions=live.get(project.id, 0), window=window)
                for project in linked
            ]
            return SessionProjects(
                session_id=session_id, projects=rows, **_page_fields(registry, counts)
            )

        return reply(await run_interactive(request.app, read))


# NOTE THE DECLARATION ORDER — load-bearing. The two static siblings are
# declared BEFORE ``/v1/desktop/projects/{key}`` below, because FastAPI
# matches routes in declaration order: a ``{key}`` route declared first would
# swallow ``search``/``timeline`` and answer with the snapshot of a project
# literally named that (a 404, in practice). The sessions search route carries
# the same load-bearing comment.
@router.get("/v1/desktop/projects/search", response_model=CRUDResponse)
async def search(
    request: Request,
    q: str = Query(default="", max_length=256),
    limit: int = Query(default=50, ge=1, le=200),
) -> CRUDResponse[Any]:
    """Ranked soft matches over the rows — see :mod:`local_operator.projects_search`.

    The tiers are the session-search contract (casefold + diacritic fold,
    prefix, bounded typo on 4+ char tokens, order-independent token-AND across
    fields) with the operator's field weights on top: title/name > description
    > tags > people > updates > progress. ``q`` is bounded at 256 characters
    (the sessions precedent) and ``limit`` at 200; the answer echoes the query
    so the client can apply only the answer whose echo equals the box.

    An EMPTY ``q`` is not a search: the answer is the LISTING's own order
    truncated to ``limit`` (the same truncation every answer carries), each row
    with score 0 and no matched fields — mirroring ``search_store``'s empty
    arm, so a caller can render this answer directly for an empty box without
    re-ranking anything.
    """
    async with errors(request):

        def read() -> ProjectSearchResults:
            registry = _registry(request)
            rows = registry.list_projects()
            counts = registry.page_counts
            if not q.strip():
                hits = [
                    ProjectSearchHit(
                        id=project.id, name=display_name(project), score=0.0, fields=[]
                    )
                    for project in _listing_order(rows)[:limit]
                ]
            else:
                hits = [
                    ProjectSearchHit(
                        id=match.id,
                        name=match.name,
                        score=match.score,
                        fields=list(match.fields),
                    )
                    for match in search_projects(rows, q, limit=limit)
                ]
                # An EXACT name past the page must survive a page FUZZY hit: a
                # client searching "hiring" must not be handed "hiring-2026"
                # while the exact row is invisible (M3). Only a PARTIAL page can
                # need this — on a whole store the ranking already saw every
                # row, so the disk scan could add nothing and is skipped (M4).
                # The fuzzy tiers stay page-scoped: ranking the whole store per
                # keystroke is the cost the page exists to avoid.
                exact_name = q.strip().casefold()
                if counts.truncated and not any(
                    hit.name.strip().casefold() == exact_name for hit in hits
                ):
                    found = registry.get_project_by_name(q.strip())
                    if found is not None and all(hit.id != found.id for hit in hits):
                        # Appended FIRST: an exact match leads the ranking.
                        hits = [
                            ProjectSearchHit(
                                id=found.id,
                                name=display_name(found),
                                score=1.0,
                                fields=["name"],
                            ),
                            *hits,
                        ][:limit]
            return ProjectSearchResults(
                projects=hits, query=q, count=len(hits), **_page_fields(registry, counts)
            )

        return reply(await run_interactive(request.app, read))


@router.get("/v1/desktop/projects/timeline", response_model=CRUDResponse)
async def timeline(request: Request) -> Response:
    """The ONE timeline document: every row's milestones, statuses derived.

    Replaces the Timeline view's per-row fan-out (one ``projects.get`` per row,
    each of which runs a runtime scan plus per-linked-session reads) with a
    single read: this route touches no session file and dials no runtime — the
    milestones are already on the rows the listing parses. Status is derived
    server-side so the client stays a painter.
    """
    async with errors(request):

        def read() -> bytes:
            registry = _registry(request)
            listed = _listing_order(registry.list_projects())
            return _reply_json_bytes(
                ProjectTimeline(
                    projects=[project_timeline_entry(project) for project in listed],
                    **_page_fields(registry),
                )
            )

        encoded = await run_interactive(request.app, read)
        return Response(content=encoded, media_type="application/json")


@router.post("/v1/desktop/projects", response_model=CRUDResponse)
async def create(body: ProjectCreate, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectSummary:
            registry = _registry(request)
            try:
                # Construction inside the try: the edit model runs the same
                # validators as the store, and its ValidationError must reach
                # this route's 422 rather than `errors()`' bare 409.
                fields = ProjectEdit(
                    name=body.name,
                    description=body.description,
                    status=body.status,
                    tags=body.tags,
                )
                created = registry.create_project(fields)
            except (
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                raise _refusal(exc, body.name) from exc
            _invalidate_shared(request)
            # A route-created project starts unlinked by design (§4.1's body
            # carries no sessions), so the live count is 0 without a scan.
            return project_summary(created, live_sessions=0, window=_window(registry))

        return reply(await run_interactive(request.app, mutate))


@router.get("/v1/desktop/projects/{key}", response_model=CRUDResponse)
async def detail(key: str, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def read() -> ProjectDetail:
            registry, found = _project_for_read(request, key)
            if found is None:
                raise _not_found(registry, key)
            view = build_project_view(found, config_dir=registry.config_dir)
            return ProjectDetail(
                project=project_view(found, window=_window(registry)),
                links=[linked_session_view(row) for row in view["sessions"]],
            )

        return reply(await run_interactive(request.app, read))


@router.patch("/v1/desktop/projects/{key}", response_model=CRUDResponse)
async def patch(key: str, body: ProjectPatch, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectSummary:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            # Only the keys the caller actually sent: an omitted key means
            # "leave it alone", and the store's edit vocabulary reads the same
            # absence from `model_fields_set`.
            payload = {field: getattr(body, field) for field in body.model_fields_set}
            # `force_done` is a flag about THIS call, not a field of the row:
            # it never reaches `ProjectEdit` (which would not know it) and
            # rides the registry keyword instead — the same door the tool uses.
            force_done = bool(payload.pop("force_done", False))
            try:
                # The EDIT MODEL is built inside the try too: it runs the same
                # validators (dates, tag grammar, estimate bounds), and a
                # ValidationError escaping to `errors()` would be answered by
                # its ``(ReceiptConflict, ValueError)`` arm — a bare 409 string,
                # not this route's 422 sentence.
                fields = ProjectEdit(**payload)
                outcome = registry.update_project(
                    found.id, fields, reporter="operator", force_done=force_done
                )
            except (
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            updated = outcome.project
            live = _live_counts(registry, [updated])
            # The store persists nothing about a forced close, so this answer
            # is the client's only chance to say "closed with N milestones
            # open" (see `ProjectPatched`).
            return project_patched(
                updated,
                live_sessions=live.get(updated.id, 0),
                window=_window(registry),
                forced_done=closed_with_open_milestones(
                    updated, force_done=force_done, was_done=found.status == "done"
                ),
            )

        return reply(await run_interactive(request.app, mutate))


@router.delete("/v1/desktop/projects/{key}", response_model=CRUDResponse)
async def remove(key: str, body: ProjectDelete, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectDeleted:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            if body.confirm.strip().casefold() != found.name.casefold():
                raise HTTPException(
                    422,
                    _wd.project_confirm_mismatch(name=repr(found.name)).envelope(
                        code="project_confirm_mismatch"
                    ),
                )
            try:
                registry.delete_project(found.id)
            except (ProjectSchemaGuardError, ProjectRegistryLockTimeout) as exc:
                # The write guard subclasses RuntimeError, and ``errors()``'s
                # generic RuntimeError arm answers 503 runtime_unreachable —
                # a reconnect remedy that can never work while the true
                # remedy ("update this build") is lost. Caught HERE so the
                # refusal matrix holds on every mutating route (QA round 1,
                # Q1: delete/link/unlink were the three that missed it).
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            return ProjectDeleted()

        return reply(await run_interactive(request.app, mutate))


@router.post("/v1/desktop/projects/{key}/links", response_model=CRUDResponse)
async def link(key: str, body: LinkMutation, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectSummary:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            try:
                project, _added = registry.link_session(found.id, body.session_id)
            except (
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                # ``ProjectSchemaGuardError`` last-but-named for the reason the
                # delete route states: it subclasses RuntimeError, so an
                # uncaught guard reaches ``errors()``'s 503 arm.
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            live = _live_counts(registry, [project])
            return project_summary(
                project, live_sessions=live.get(project.id, 0), window=_window(registry)
            )

        return reply(await run_interactive(request.app, mutate))


@router.delete("/v1/desktop/projects/{key}/links/{session_id}", response_model=CRUDResponse)
async def unlink(key: str, session_id: str, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectSummary:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            try:
                project, _removed = registry.unlink_session(found.id, session_id)
            except (
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            live = _live_counts(registry, [project])
            return project_summary(
                project, live_sessions=live.get(project.id, 0), window=_window(registry)
            )

        return reply(await run_interactive(request.app, mutate))


@router.post("/v1/desktop/projects/{key}/milestones", response_model=CRUDResponse)
async def milestone(key: str, body: MilestoneMutation, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectView:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            try:
                fields = MilestoneEdit(
                    **{field: getattr(body, field) for field in body.model_fields_set}
                )
                project, _action = registry.set_milestone(found.id, fields)
            except (
                KeyError,
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            return project_view(project, window=_window(registry))

        return reply(await run_interactive(request.app, mutate))


@router.delete("/v1/desktop/projects/{key}/milestones/{name}", response_model=CRUDResponse)
async def milestone_remove(key: str, name: str, request: Request) -> CRUDResponse[Any]:
    async with errors(request):

        def mutate() -> ProjectView:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            try:
                project, _action = registry.set_milestone(
                    found.id, MilestoneEdit(name=name, remove=True)
                )
            except (
                KeyError,
                ValueError,
                ValidationError,
                ProjectSchemaGuardError,
                ProjectRegistryLockTimeout,
            ) as exc:
                raise _refusal(exc, key) from exc
            _invalidate_shared(request)
            return project_view(project, window=_window(registry))

        return reply(await run_interactive(request.app, mutate))


@router.post("/v1/desktop/projects/{key}/request-update", response_model=CRUDResponse)
async def request_update(key: str, request: Request) -> CRUDResponse[Any]:
    """Ask the project's LINKED sessions to post a progress update.

    One check-in per linked session (``project.sessions`` only — never the
    coordination half), delivered through the shared peer-send core as a
    mailbox drop with ``wake=True``, strictly sequentially, and awaited here so
    the sends complete even if the UI closes (design freeze). Per-session
    outcomes are three-way (``delivered``/``unconfirmed``/``failed``); a batch
    never fails whole. A 60 s per-project cooldown refuses a repeat, with the
    same sentence the UI shows. See :mod:`local_operator.server.request_update`
    for the loop, the frozen message and the outcome vocabulary.

    ``message`` is the governing sentence for the state, so the response is
    built here rather than through ``reply()``: its fixed session-flavoured
    line would replace a cooldown refusal the client must read character for
    character.
    """
    async with errors(request):

        def resolve() -> tuple[ProjectRegistry, Project]:
            registry = _registry(request)
            found = _find(registry, key)
            if found is None:
                raise _not_found(registry, key)
            return registry, found

        registry, project = await run_interactive(request.app, resolve)
        message, result = await request_updates(registry, project)
        _invalidate_shared(request)
        return CRUDResponse(status=200, message=message, result=result)


@router.get(
    "/v1/desktop/projects/{key}/attachments/{filename}",
    response_class=Response,
)
async def project_attachment(key: str, filename: str, request: Request) -> Response:
    """Serve one stored project attachment, transparently decoding ``.zst``.

    Only files explicitly referenced by ``project.updates[].attachments`` inside
    ``<projects_dir>/attachments/<project_id>/`` are servable: callers never
    reach arbitrary paths, and closed-project ``.zst`` archives decompress to
    their underlying bytes and MIME type.
    """
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
        or filename.startswith(".")
    ):
        raise HTTPException(
            404, _wd.requested_not_found().envelope(code="project_attachment_not_found")
        )

    async with errors(request):

        def load() -> tuple[bytes, str]:
            registry, found = _project_for_read(request, key)
            if found is None:
                raise _not_found(registry, key)
            att_root = (registry.projects_dir / "attachments" / found.id).resolve()
            matched_path: Path | None = None
            for upd in found.updates:
                for att in upd.attachments:
                    if not att.path:
                        continue
                    candidate = Path(att.path)
                    if candidate.name != filename:
                        continue
                    try:
                        if is_link(candidate):
                            continue
                        resolved = candidate.resolve()
                        if resolved.is_relative_to(att_root):
                            matched_path = resolved
                            break
                    except OSError:
                        continue
                if matched_path is not None:
                    break
            if matched_path is None:
                raise HTTPException(
                    404, _wd.requested_not_found().envelope(code="project_attachment_not_found")
                )
            try:
                return read_project_attachment(matched_path)
            except (OSError, ValueError):
                raise HTTPException(
                    404, _wd.requested_not_found().envelope(code="project_attachment_not_found")
                ) from None

        data, content_type = await run_interactive(request.app, load)
    return Response(
        content=data,
        media_type=content_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        },
    )
