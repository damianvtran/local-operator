"""The core import service every surface calls.

One service owns selection, idempotency, target creation, batching, memory and
cancellation. Routes/CLI/TUI/agent tools are thin adapters over this class; none
of them may parse a foreign store or write a target transcript themselves.

**Idempotency is derived from the manifest, not from luck.** A complete manifest
with an unchanged source fingerprint is a no-op. A grown source appends only
rows whose deterministic ids are missing, but ONLY while the target's byte
prefix still matches the manifest: if the user edited/compacted the target, the
service imports a fresh copy with a deterministic suffix instead of appending to
their work. A rotated source (shorter file or a changed prefix) likewise gets a
new copy, never a splice. A restored external blob does not change an existing
message: the journal fingerprint ignores blob files, and append-only resume
leaves committed rows and their missing-blob diagnostic intact.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from local_operator.harness_import import manifest as manifest_store
from local_operator.harness_import import memory as memory_import
from local_operator.harness_import import store, titles
from local_operator.harness_import.mapping import MappedSession, build_mapped_session
from local_operator.harness_import.sources.antigravity import AntigravityAdapter
from local_operator.harness_import.sources.base import (
    SnapshotSourceAdapter,
    SourceAdapter,
    paginate_sessions,
)
from local_operator.harness_import.sources.chatgpt import ChatGPTAdapter
from local_operator.harness_import.sources.children import acyclic, linked_ids
from local_operator.harness_import.sources.claude import ClaudeAdapter
from local_operator.harness_import.sources.claude import resolve_root as claude_root
from local_operator.harness_import.sources.codex import CodexAdapter
from local_operator.harness_import.sources.codex import resolve_root as codex_root
from local_operator.harness_import.sources.grokbot import GrokBotAdapter, snapshot_label
from local_operator.harness_import.sources.omp import PiFamilyAdapter
from local_operator.harness_import.sources.registry import build_adapters
from local_operator.harness_import.types import (
    IMAGE_BLOB_MISSING,
    PREVIEW_TOKENS_MAX,
    PREVIEW_TTL_SECONDS,
    ImportDiagnostic,
    ImportPreview,
    ImportProgress,
    ImportRequest,
    ImportResult,
    ImportWarning,
    MemoryRecord,
    SessionKey,
    SessionPage,
    SessionResult,
    SourceInfo,
    SourceSession,
)
from local_operator.i18n.keys import wire_harness_import_detail as _import_details
from local_operator.session.creation import ensure_session_created_at
from local_operator.session.transcript import ENTRY_COMPACTION, Transcript

#: Bounded write batch: rows and bytes. A batch is always extended past an
#: anchor that lands later, so replay never sees a dangling ``first_kept_entry_id``.
BATCH_ROWS = 200
BATCH_BYTES = 4 * 1024 * 1024
# Keep the existing service API for tool callers; adapters share the same rules.
TITLE_MAX = titles.TITLE_MAX
normalise_title = titles.normalise_title
#: Only legacy counted discovery uses this cache. Desktop presence probes and
#: selected-source listings recheck the filesystem on every request.
SOURCE_CACHE_SECONDS = 30.0


class _TeamBindingUnavailable(RuntimeError):
    """Discard an incomplete new binding before importing the chat unassigned."""


class _ImportCancelled(RuntimeError):
    """Raised between write batches when the operator cancelled the job."""


def target_session_id(source: str, source_id: str) -> str:
    payload = f"lop-harness-import/v1\0{source}\0{source_id}"
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _is_unpatched(adapter: SourceAdapter, method_name: str, base_cls: type) -> bool:
    return method_name not in adapter.__dict__ and getattr(
        type(adapter), method_name, None
    ) is getattr(base_cls, method_name, None)


def _source_info_from_sessions(
    adapter: SourceAdapter,
    sessions: Sequence[SourceSession],
    *,
    has_warnings: bool = False,
) -> SourceInfo:
    try:
        info = adapter.probe()
    except OSError:
        info = SourceInfo(
            source=adapter.source,  # type: ignore[arg-type]
            label=getattr(adapter, "label", adapter.source),
            root=None,
            detected=bool(sessions or has_warnings),
        )
    if sessions or has_warnings:
        info.detected = True
    info.session_count = len(sessions)
    found = {row.availability for row in sessions}
    if "full" in found:
        info.availability = "full"
    elif "metadata_only" in found:
        info.availability = "metadata_only"
    elif found:
        info.availability = "unsupported"
    elif isinstance(adapter, AntigravityAdapter) or (
        isinstance(adapter, ChatGPTAdapter) and not has_warnings
    ):
        info.availability = "full"
    else:
        info.availability = "unsupported"
    return info


class HarnessImportService:
    def __init__(self, config: Path, *, importing_session_id: str = "harness-import"):
        self.config = Path(config)
        self.importing_session_id = re.sub(r"[^A-Za-z0-9_.-]", "-", importing_session_id)[:64]
        self.adapters: dict[str, SourceAdapter] = build_adapters(self.config)
        self._cancel = threading.Event()
        self._lock = store.ImportLock(self.config)
        self._sources_cache: tuple[float, list[SourceInfo]] | None = None
        self._sources_lock = threading.Lock()
        # Desktop previews belong to this app/config, never to a global ID map.
        # Like the agent registry they retain no transcript bodies and expire on restart.
        self._previews: OrderedDict[str, tuple[float, ImportRequest]] = OrderedDict()

    # -- discovery ----------------------------------------------------------

    def warm_browse(self, cancelled: threading.Event) -> None:
        # The desktop picks the first detected source. Warm just the leading
        # adapter's bounded metadata index, never staged exports or memory.
        adapter = self.adapters.get("claude")
        if isinstance(adapter, ClaudeAdapter):
            adapter.warm_browse(cancelled)

    async def sources(self, *, presence_only: bool = False) -> list[SourceInfo]:
        def presence() -> list[SourceInfo]:
            rows: list[SourceInfo] = []
            for adapter in self.adapters.values():
                try:
                    rows.append(adapter.probe())
                except Exception as exc:
                    # One broken store must not hide the rest. A parser error
                    # can contain private source text, so log only its type.
                    logging.getLogger(__name__).warning(
                        "Import discovery failed for %s (%s)", adapter.source, type(exc).__name__
                    )
            return rows

        def counted() -> list[SourceInfo]:
            with self._sources_lock:
                cached = self._sources_cache
                if cached is not None and time.monotonic() - cached[0] < SOURCE_CACHE_SECONDS:
                    return list(cached[1])
                # Legacy clients treat any omitted source as a deletion. Fail
                # the request rather than publish or cache a partial inventory.
                rows = [adapter.detect() for adapter in self.adapters.values()]
                self._sources_cache = (time.monotonic(), rows)
                return list(rows)

        # A concurrent counted scan must never delay the Settings selector.
        return await asyncio.to_thread(presence if presence_only else counted)

    async def browse_sessions(self, source: str) -> tuple[list[SourceSession], list[ImportWarning]]:
        """Give the terminal archive rows and empty-inventory diagnostics from one scan."""
        adapter = self.adapters.get(source)
        if source in ("chatgpt", "grokbot") and isinstance(adapter, SnapshotSourceAdapter):
            scan = await asyncio.to_thread(adapter.scan, snapshot_ids=set())
            return scan.sessions, scan.warnings
        # Preserve the ordinary listing policy for all other adapters.
        return await self.list_sessions(source), []

    async def browse_page(
        self,
        source: str,
        *,
        include_subagents: bool = False,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
    ) -> SessionPage:
        """Return one paginated slice of browse sessions for ``source``."""
        adapter = self.adapters.get(source)
        if adapter is None:
            raise ValueError(f"unknown import source: {source}")
        status = store.BrowseStatus()
        browse_fn = getattr(adapter, "browse_page", None)
        if browse_fn is not None:
            return await asyncio.to_thread(
                browse_fn,
                limit=limit,
                cursor=cursor,
                query=query,
                include_subagents=include_subagents,
                status=status,
            )
        sessions = await self.list_sessions(
            source, include_subagents=include_subagents, browse=False, status=status
        )
        return paginate_sessions(
            sessions,
            limit=limit,
            cursor=cursor,
            query=query,
            complete=status.complete,
            total_if_unfiltered=len(sessions),
        )

    async def resolve_sessions(
        self,
        source: str,
        session_ids: Sequence[str],
        *,
        include_subagents: bool = False,
        full_validation: bool = False,
    ) -> tuple[list[SourceSession], bool]:
        """Resolve an explicit set of session IDs in O(K) where supported."""
        adapter = self.adapters.get(source)
        if adapter is None:
            raise ValueError(f"unknown import source: {source}")
        status = store.BrowseStatus()
        resolve_fn = getattr(adapter, "resolve_sessions", None)
        if resolve_fn is not None:
            rows = await asyncio.to_thread(
                resolve_fn,
                session_ids,
                include_subagents=include_subagents,
                status=status,
                full_validation=full_validation,
            )
            return rows, status.complete
        page = await self.browse_page(source, include_subagents=include_subagents, limit=None)
        wanted = set(session_ids)
        return [s for s in page.sessions if s.source_id in wanted], page.complete

    async def list_sessions(
        self,
        source: str,
        *,
        include_subagents: bool = False,
        browse: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> list[SourceSession]:
        adapter = self.adapters.get(source)
        if adapter is None:
            raise ValueError(f"unknown import source: {source}")
        if browse:
            page = await self.browse_page(source, include_subagents=include_subagents, limit=None)
            if status is not None and not page.complete:
                status.complete = False
            return page.sessions
        if isinstance(adapter, SnapshotSourceAdapter):
            scan = await asyncio.to_thread(adapter.scan, snapshot_ids=set())
            # Only archive-level failures mean records/shards could not be
            # listed. Adapters may also report diagnostics for listed IDs.
            if status is not None and any(not w.session_id for w in scan.warnings):
                status.complete = False
            # This metadata-only shortcut bypasses the adapter's listing filter.
            if include_subagents:
                return scan.sessions
            return [session for session in scan.sessions if session.kind != "subagent"]
        if status is not None and isinstance(
            adapter, (AntigravityAdapter, CodexAdapter, PiFamilyAdapter)
        ):
            return await asyncio.to_thread(
                adapter.list_sessions, include_subagents=include_subagents, status=status
            )
        return await asyncio.to_thread(adapter.list_sessions, include_subagents=include_subagents)

    def _select(
        self,
        request: ImportRequest,
        *,
        warnings: list[ImportWarning],
        discovered: dict[str, SourceInfo] | None = None,
    ) -> list[tuple[SourceAdapter, SourceSession]]:
        selected: list[tuple[SourceAdapter, SourceSession]] = []
        scoped_warnings: list[ImportWarning] = []
        names = request.sources or list(self.adapters if request.all else request.session_ids)
        for name in dict.fromkeys(names):
            wanted = request.session_ids.get(name, [])
            if not request.all and not wanted:
                continue
            adapter = self.adapters.get(name)
            if adapter is None:
                continue
            expand = request.include_subagents and not (request.all or request.exact_session_ids)
            # Journals and sidecars can expose a cheap, source-local link index.
            # Resolve just that closure, not every transcript body in the store.
            lookup = getattr(adapter, "child_links", None)
            # Exact resolvers verify current ancestry themselves. Never expand
            # from a pinned ID, or scan all its sidecars a second time.
            links = acyclic(lookup()) if expand and lookup else {}
            candidates = linked_ids(wanted, links) if expand else wanted
            if isinstance(adapter, SnapshotSourceAdapter):
                if (
                    not request.all
                    and wanted
                    and isinstance(adapter, (ChatGPTAdapter, GrokBotAdapter))
                    and _is_unpatched(adapter, "scan", type(adapter))
                ):
                    resolve_warnings: list[ImportWarning] = []
                    sessions = adapter.resolve_sessions(
                        wanted,
                        include_subagents=request.include_subagents,
                        full_validation=True,
                        warnings_out=resolve_warnings,
                    )
                    for warning in resolve_warnings:
                        if name == "grokbot" and warning.session_id:
                            scoped_warnings.append(warning)
                        else:
                            warnings.append(warning)
                    if discovered is not None:
                        discovered[name] = _source_info_from_sessions(
                            adapter, sessions, has_warnings=bool(resolve_warnings)
                        )
                else:
                    # Previews need identities but not event bodies. A job can ask
                    # its adapter to prepare only the approved IDs for later reads.
                    snapshot_ids = (
                        set() if discovered is not None else (None if request.all else set(wanted))
                    )
                    scan = adapter.scan(snapshot_ids=snapshot_ids)
                    sessions = [
                        session
                        for session in scan.sessions
                        if request.include_subagents or session.kind != "subagent"
                    ]
                    # A snapshot scan inventories every row. Only report per-session
                    # counts for the final selection; retain archive-wide diagnostics.
                    for warning in scan.warnings:
                        if name == "grokbot" and warning.session_id:
                            scoped_warnings.append(warning)
                        else:
                            warnings.append(warning)
                    if discovered is not None:
                        discovered[name] = scan.info
            else:
                base_cls: type = (
                    PiFamilyAdapter if isinstance(adapter, PiFamilyAdapter) else type(adapter)
                )
                resolve_fn = getattr(adapter, "resolve_sessions", None)
                if (
                    not request.all
                    and wanted
                    and resolve_fn is not None
                    # Codex stores the spawn relationship in the rollout header.
                    # Its indexed listing already resolves the authoritative path.
                    and not (expand and isinstance(adapter, CodexAdapter))
                    and _is_unpatched(adapter, "list_sessions", base_cls)
                ):
                    sessions = resolve_fn(
                        candidates,
                        # Antigravity journals have no parent field. During
                        # expansion the external index above annotates them.
                        include_subagents=request.include_subagents
                        and not (expand and isinstance(adapter, AntigravityAdapter)),
                        full_validation=True,
                    )
                else:
                    sessions = adapter.list_sessions(include_subagents=request.include_subagents)
                if discovered is not None:
                    discovered[name] = _source_info_from_sessions(adapter, sessions)
            if request.include_subagents:
                if lookup is None:
                    # OpenCode validates staged parent chains during its scan;
                    # Codex requires an explicit thread_spawn, never just a fork.
                    links = acyclic(
                        {
                            row.source_id: row.parent_source_id
                            for row in sessions
                            if row.kind == "subagent"
                            and row.parent_source_id
                            and not row.fork_parent_source_id
                        }
                    )
                for row in sessions:
                    if row.source_id in links:
                        row.kind = "subagent"
                        row.parent_source_id = links[row.source_id]
            if request.all and request.include_subagents:
                # A preview can report unavailable children without authorizing
                # a transcript that materializes only after that preview.
                available = []
                for row in sessions:
                    if row.kind == "subagent" and row.availability != "full":
                        warnings.append(
                            ImportWarning(
                                name,
                                row.source_id,
                                "session_not_found",
                                f"{name}:{row.source_id} (session_not_found)",
                            )
                        )
                    else:
                        available.append(row)
                sessions = available
            if not request.all:
                # An explicit selection may have become stale since preview.
                # Missing IDs are outcomes to report, never a fallback to all.
                by_id = {session.source_id: session for session in sessions}
                if expand:
                    # A missing root never grants access to an orphan; recheck
                    # reachability after actual resolution, not only discovery.
                    # A broken auto-child must not become newly readable after
                    # approval. Report it without adding it to the pinned IDs.
                    readable = {sid for sid, row in by_id.items() if row.availability == "full"}
                    explicit = set(wanted)
                    reachable = linked_ids(
                        wanted,
                        {child: parent for child, parent in links.items() if parent in readable},
                    )
                    wanted = [sid for sid in reachable if sid in explicit or sid in readable]
                    for sid in reachable:
                        if sid not in explicit and sid not in readable:
                            warnings.append(
                                ImportWarning(
                                    name,
                                    sid,
                                    "session_not_found",
                                    f"{name}:{sid} (session_not_found)",
                                )
                            )
                sessions = []
                for sid in dict.fromkeys(wanted):
                    if sid in by_id:
                        sessions.append(by_id[sid])
                    else:
                        # Both the structured warning and its diagnostic keep
                        # the source: two adapters can report the same ID.
                        code = "session_not_found"
                        label = snapshot_label(sid) if name == "grokbot" else f"{name}:{sid}"
                        warnings.append(ImportWarning(name, sid, code, f"{label} ({code})"))
            selected.extend((adapter, session) for session in sessions)
        # Same source session selected twice in one job: one target, one row set.
        deduped: dict[tuple[str, str], tuple[SourceAdapter, SourceSession]] = {}
        for adapter, session in selected:
            deduped[(adapter.source, session.source_id)] = (adapter, session)
        ordered = sorted(
            deduped.values(), key=lambda item: (item[1].source, item[1].updated_ts), reverse=False
        )
        if request.max_sessions is not None:
            if request.include_subagents:
                # Keep historical time order among roots; an older child must
                # not displace its parent when a caller bounds the selection.
                parents = {
                    (a.source, row.source_id): (a.source, row.parent_source_id)
                    for a, row in ordered
                    if row.kind == "subagent"
                    and row.parent_source_id
                    and (a.source, row.parent_source_id) in deduped
                }
                keys = [(a.source, row.source_id) for a, row in ordered]
                roots = [key for key in keys if key not in parents]
                priority = linked_ids(roots, parents)
                ordered = [deduped[key] for key in dict.fromkeys([*priority, *keys])]
            ordered = ordered[: max(0, request.max_sessions)]
        if scoped_warnings:
            cohort = {(a.source, s.source_id): s for a, s in ordered}
            caveat: ImportWarning | None = None
            for warning in scoped_warnings:
                session = cohort.get((warning.source, warning.session_id))
                if session is None:
                    continue
                if warning.code == "grokbot_snapshot":
                    # A standalone listing needs the caveat on each window. Lift
                    # it only here, after selection: an archive-level warning at
                    # scan time would signal an incomplete discovery inventory.
                    session.warnings = [
                        message for message in session.warnings if message != warning.message
                    ]
                    caveat = ImportWarning(warning.source, "", warning.code, warning.message)
                else:
                    warnings.append(warning)
            if caveat:
                warnings.insert(0, caveat)
        return ordered

    # -- preview ------------------------------------------------------------

    async def preview(self, request: ImportRequest) -> ImportPreview:
        return await asyncio.to_thread(self._preview_sync, request)

    def remember_preview(self, request: ImportRequest, preview: ImportPreview) -> str:
        token = secrets.token_urlsafe()
        worker = preview.worker_request(request)
        self._previews[token] = (time.monotonic() + PREVIEW_TTL_SECONDS, worker)
        while len(self._previews) > PREVIEW_TOKENS_MAX:
            self._previews.popitem(last=False)
        return token

    def prepared_import(self, token: str, request: ImportRequest) -> ImportRequest | None:
        """Match the desktop wire selection; use only server-held worker state."""
        record = self._previews.get(token)
        if record is None or record[0] <= time.monotonic():
            return None
        worker = record[1]

        def scope(selection: ImportRequest) -> ImportRequest:
            # Ignore only order and the private pins; a new option participates
            # in equality by default. Duplicate or omitted IDs cannot match.
            return replace(
                selection,
                sources=sorted(
                    selection.session_ids if selection.sources is None else selection.sources
                ),
                session_ids={k: sorted(v) for k, v in selection.session_ids.items()},
                exact_session_ids=False,
                claude_project_pins=None,
                snapshot_identities=(),
                approved_sessions=None,
            )

        return worker if worker.session_ids and scope(request) == scope(worker) else None

    def consume_preview(self, token: str) -> None:
        # Admission and consumption run together on the app event loop; a busy
        # registry has not accepted a writer and must not burn the approval.
        del self._previews[token]

    def _preview_sync(self, request: ImportRequest) -> ImportPreview:
        preview = ImportPreview()
        discovered: dict[str, SourceInfo] = {}
        selected = self._select(request, warnings=preview.warnings, discovered=discovered)
        preview.warnings.extend(self._option_warnings(request))
        for adapter, session in selected:
            if session.snapshot_digest is not None:
                preview.snapshot_identities[adapter.source, session.source_id] = (
                    session.availability,
                    session.snapshot_digest,
                )
            row = session.to_dict()
            row["target_session_id"] = target_session_id(adapter.source, session.source_id)
            manifests = self._existing_manifests(session, adapter.source)
            row["already_imported"] = any(
                manifest.get("status") == "complete" for manifest in manifests
            )
            warnings = list(session.warnings)
            messages = session.message_count or 0
            compactions = session.compaction_count or 0
            # Preview must stay a metadata/count pass: it never builds the full
            # mapped object graph a real import needs (design §6).
            counter = getattr(adapter, "preview_counts", None)
            if session.availability == "full" and counter is not None:
                try:
                    messages, compactions = counter(session)
                except Exception as exc:  # noqa: BLE001 - a preview reports, never crashes
                    warnings.append(f"body unreadable: {type(exc).__name__}")
                    preview.warnings.append(
                        ImportWarning(
                            source=adapter.source,
                            session_id=session.source_id,
                            code="preview_failed",
                            message=f"body unreadable: {type(exc).__name__}",
                        )
                    )
            row["message_count"] = messages
            row["message_count_estimated"] = True
            preview.message_counts_estimated = True
            row["compaction_count"] = compactions
            row["warnings"] = warnings
            preview.total_messages += messages
            preview.total_compactions += compactions
            preview.total_sessions += 1
            preview.sessions.append(row)
        if preview.total_sessions:
            preview.warnings.append(
                ImportWarning(
                    source="",
                    session_id="",
                    code="preview_counts_estimated",
                    message=(
                        "Message counts are estimates from source metadata; the "
                        "import may emit fewer after branch/segment selection."
                    ),
                )
            )
        if request.include_memory:
            for source, sessions in self._sessions_by_source(selected).items():
                try:
                    records = self._read_memory(
                        request, source, sessions, preview.warnings, preview=preview
                    )
                except Exception as exc:  # noqa: BLE001
                    preview.warnings.append(
                        ImportWarning(
                            source=source,
                            session_id="",
                            code="memory_preview_failed",
                            message=f"memory unreadable: {type(exc).__name__}",
                        )
                    )
                    continue
                total, global_tokens = memory_import.project_memory(records)
                preview.total_memory_records += len(records)
                preview.projected_memory_tokens += total
                preview.projected_global_tokens += global_tokens
                if request.include_instructions and any(
                    row.scope_hint == "instruction" for row in records
                ):
                    preview.instruction_review_paths.append(
                        str(memory_import.instruction_path(self.config, source))
                    )
        # Discovery outside the preview's scope belongs to the sources endpoint;
        # reading an unrelated staged archive here would repeat work and cross scope.
        preview.sources = [
            discovered[name].to_dict() for name in self.adapters if name in discovered
        ]
        return preview

    # -- import -------------------------------------------------------------

    async def import_sessions(
        self,
        request: ImportRequest,
        progress: Callable[[ImportProgress], None] | None = None,
    ) -> ImportResult:
        result = ImportResult(job_id=uuid.uuid4().hex[:12])
        state = ImportProgress(
            job_id=result.job_id,
            state="running",
            phase="selecting",
            started_at=time.time(),
            updated_at=time.time(),
        )
        if not self._lock.acquire():
            result.state = "failed"
            result.error = "another import is already running"
            state.state = "failed"
            state.error = result.error
            if progress:
                progress(state)
            return result

        def emit(phase: str, **changes: Any) -> None:
            state.phase = phase
            for key, value in changes.items():
                setattr(state, key, value)
            state.updated_at = time.time()
            if progress:
                progress(state)

        try:
            selected = await asyncio.to_thread(self._select, request, warnings=result.warnings)
            approved = self._approved_cohort(request, selected)
            # Import and memory must agree on the approved inputs. In particular,
            # an unsupported preview row must never be promoted by re-staging it
            # with readable text while the approval prompt is up.
            memory_eligible: list[tuple[SourceAdapter, SourceSession]] = []
            result.warnings.extend(self._option_warnings(request))
            emit("importing", total=len(selected))
            imported_by_thread: dict[str, dict[str, str]] = {}
            imported_by_cwd: dict[str, dict[str, list[str]]] = {}
            session_dirs: dict[str, Path] = {}
            for index, (adapter, session) in enumerate(selected):
                if self._cancel.is_set():
                    result.state = "cancelled"
                    state.state = "cancelled"
                    emit("cancelled")
                    break
                emit(
                    "session",
                    source=adapter.source,
                    session_id=session.source_id,
                    completed=index,
                    total=len(selected),
                )
                if (adapter.source, session.source_id) in approved:
                    outcome = await asyncio.to_thread(
                        self._import_one, adapter, session, request, result
                    )
                    # A staged range or linked journal can also fail its read-time
                    # identity check. Never send those failures to a memory reader.
                    if outcome.outcome != "failed" or (
                        session.snapshot_digest is None and not request.include_subagents
                    ):
                        memory_eligible.append((adapter, session))
                else:
                    # Full paths, internal digests and staged text stay private.
                    message = ImportDiagnostic(
                        "Conversation or ancestry changed since preview; preview it again.",
                        partial(
                            _import_details.chatgpt_archive_changed,
                            file=(
                                snapshot_label(session.source_id)
                                if adapter.source == "grokbot"
                                else session.source_id
                            ),
                        ),
                    )
                    outcome = SessionResult(
                        source=adapter.source,
                        source_id=session.source_id,
                        outcome="failed",
                        warnings=[message],
                    )
                    result.warnings.append(
                        ImportWarning(
                            adapter.source,
                            session.source_id,
                            "snapshot_changed_since_preview",
                            message,
                        )
                    )
                result.sessions.append(outcome)
                if outcome.target_session_id and outcome.outcome in (
                    "imported",
                    "resumed",
                    "skipped_already_imported",
                ):
                    # Foreign IDs and CWDs are only meaningful within one source.
                    # A verified existing target is safe to attach memory to on a rerun.
                    imported_by_thread.setdefault(adapter.source, {})[
                        session.source_id
                    ] = outcome.target_session_id
                    session_dirs[outcome.target_session_id] = (
                        self.config / "sessions" / outcome.target_session_id
                    )
                    if session.cwd:
                        imported_by_cwd.setdefault(adapter.source, {}).setdefault(
                            session.cwd, []
                        ).append(outcome.target_session_id)
                emit(
                    "session",
                    source=adapter.source,
                    session_id=session.source_id,
                    completed=index + 1,
                    total=len(selected),
                    results=[row.to_dict() for row in result.sessions],
                )
                if self._cancel.is_set():
                    result.state = "cancelled"
                    state.state = "cancelled"
                    emit("cancelled")
                    break
                if outcome.outcome == "failed":
                    continue
            result.messages = sum(row.messages for row in result.sessions)
            result.compactions = sum(row.compactions for row in result.sessions)
            result.redactions = sum(row.redactions for row in result.sessions)
            if request.include_memory and result.state != "cancelled":
                emit("memory")
                await asyncio.to_thread(
                    self._import_memory,
                    request,
                    memory_eligible,
                    imported_by_thread,
                    imported_by_cwd,
                    session_dirs,
                    result,
                )
            if self._cancel.is_set():
                result.state = "cancelled"
                state.state = "cancelled"
            elif result.state != "cancelled":
                result.state = "done"
                state.state = "done"
            emit("done")
            return result
        except Exception as exc:  # noqa: BLE001 - the job reports its own failure
            result.state = "failed"
            result.error = f"{type(exc).__name__}: {exc}"
            state.state = "failed"
            state.error = result.error
            emit("failed")
            return result
        finally:
            self._lock.release()

    def clear_cancel(self) -> None:
        """Clear a previous/cancel-in-queue request before a NEW job starts.

        This lives on the service but is called by ``JOBS.start`` before the
        task is scheduled: clearing inside ``import_sessions`` would discard a
        cancel that arrived while the job was still queued.
        """
        self._cancel.clear()

    def cancel(self) -> bool:
        self._cancel.set()
        return True

    # -- per-session --------------------------------------------------------

    @staticmethod
    def _approved_cohort(
        request: ImportRequest, selected: list[tuple[SourceAdapter, SourceSession]]
    ) -> set[SessionKey]:
        # Validate the whole resolved graph *before* any writes, independent of
        # timestamps. A missing, reparented or changed slot invalidates all its
        # implicit descendants, but cannot veto an independent explicit pick.
        snapshots = dict(request.snapshot_identities)
        pins = request.approved_sessions
        roots: set[SessionKey] = set()
        links: dict[SessionKey, SessionKey] = {}
        for adapter, row in selected:
            key = (adapter.source, row.source_id)
            identity = snapshots.get(key)
            if identity is not None and identity != (row.availability, row.snapshot_digest):
                continue
            if pins is None:
                roots.add(key)
                continue
            pin = pins.get(key)
            if (
                pin is None
                or not pin.matches(row)
                or (identity is None and row.snapshot_digest is not None)
            ):
                continue
            if pin.explicit:
                roots.add(key)
            elif pin.kind == "subagent" and pin.parent and pin.availability == "full":
                parent = (adapter.source, pin.parent)
                if parent in pins and pins[parent].availability == "full":
                    links[key] = parent
        return set(linked_ids(roots, links)) if links else roots

    def _import_one(
        self,
        adapter: SourceAdapter,
        session: SourceSession,
        request: ImportRequest,
        result: ImportResult,
    ) -> SessionResult:
        outcome = SessionResult(
            source=adapter.source, source_id=session.source_id, warnings=list(session.warnings)
        )
        if session.availability != "full":
            outcome.outcome = "metadata_only"
            return outcome
        try:
            # Antigravity owns journal revision and append validation; it must
            # not fall through to either the archive or generic file path.
            if isinstance(adapter, AntigravityAdapter):
                return self._import_antigravity(adapter, session, outcome)
            manifests = self._existing_manifests(session, adapter.source)
            latest = manifests[0] if manifests else None
            # A snapshot adapter can fingerprint the selected conversation rather
            # than its shared container. It owns validation at read time; never
            # fall back to the container's prefix or append semantics.
            # An embedded Pi child shares a file with its siblings. Its own
            # digest, not the growth of that file, determines sameness.
            if isinstance(adapter, SnapshotSourceAdapter) or (
                isinstance(adapter, PiFamilyAdapter) and session.snapshot_digest is not None
            ):
                is_snapshot = True
                grew = False
                fingerprint = adapter.snapshot_fingerprint(session)
            else:
                is_snapshot = False
                fingerprint, grew = self._journal_identity(adapter, session, latest)
            if latest is not None:
                directory = Path(str(latest["target_session_dir"]))
                prefix_ok = manifest_store.prefix_sha256(directory) == latest.get(
                    "target_prefix_sha256"
                )
                same_source = latest.get("source_fingerprint") == fingerprint
                committed = Transcript(directory).entry_ids()
                if latest.get("status") == "partial":
                    # A crash left the rows we managed to write. Re-enter the
                    # SAME directory when the source is still a superset of
                    # those rows; a rewritten source needs a fresh copy. A
                    # changed snapshot is a rewrite even if the IDs stayed the same.
                    mapped = self._map(adapter, session)
                    if (is_snapshot and not same_source) or (
                        committed - {row.id for row in mapped.rows}
                    ):
                        return self._create(
                            adapter,
                            session,
                            self._allocate_directory(
                                adapter.source, session.source_id, force_new=True
                            ),
                            fingerprint,
                            outcome,
                            latest,
                            mapped,
                        )
                    if committed:
                        self._carry_missing_blob_warning(latest, mapped.warnings)
                    return self._create(
                        adapter,
                        session,
                        directory,
                        fingerprint,
                        outcome,
                        self._carried_predecessor(latest),
                        mapped,
                    )
                if prefix_ok and same_source:
                    outcome.outcome = "skipped_already_imported"
                    outcome.target_session_id = str(latest.get("target_session_id") or "")
                    self._carry_missing_blob_warning(latest, outcome.warnings)
                    return outcome
                if prefix_ok and grew:
                    mapped = self._map(adapter, session)
                    # SOURCE-GENERIC rewrite check: a linear append keeps every
                    # already-committed row id in the new mapping. A Claude
                    # /rewind branch or a Codex thread_rolled_back drops rows
                    # from the active path, so those ids disappear. Never
                    # splice a rewritten source into the existing transcript:
                    # allocate a new deterministic target and record the old
                    # one as predecessor.
                    if committed - {row.id for row in mapped.rows}:
                        return self._create(
                            adapter,
                            session,
                            self._allocate_directory(
                                adapter.source, session.source_id, force_new=True
                            ),
                            fingerprint,
                            outcome,
                            latest,
                            mapped,
                        )
                    return self._resume(
                        adapter, session, latest, directory, fingerprint, outcome, mapped
                    )
                # Rotated source or user-edited target: a fresh deterministic
                # copy, never an append to bytes we do not own.
                return self._create(
                    adapter,
                    session,
                    self._allocate_directory(adapter.source, session.source_id, force_new=True),
                    fingerprint,
                    outcome,
                    latest,
                )
            return self._create(
                adapter,
                session,
                self._allocate_directory(adapter.source, session.source_id),
                fingerprint,
                outcome,
                None,
            )
        except _ImportCancelled:
            outcome.outcome = "failed"
            outcome.warnings.append("import cancelled")
            return outcome
        except Exception as exc:  # noqa: BLE001 - one bad session cannot kill the job
            outcome.outcome = "failed"
            diagnostic = f"{type(exc).__name__}: {exc}"
            if exc.args and isinstance(exc.args[0], ImportDiagnostic):
                diagnostic = ImportDiagnostic(diagnostic, exc.args[0].key)
            outcome.warnings.append(diagnostic)
            result.warnings.append(
                ImportWarning(
                    source=adapter.source,
                    session_id=session.source_id,
                    code="import_failed",
                    message=diagnostic,
                )
            )
            return outcome

    def _map(self, adapter: SourceAdapter, session: SourceSession) -> MappedSession:
        events = list(adapter.read_session(session))
        return build_mapped_session(
            events,
            source=adapter.source,
            source_session_id=session.source_id,
            default_created_ts=session.created_ts,
        )

    @staticmethod
    def _journal_identity(
        adapter: SourceAdapter, session: SourceSession, latest: dict[str, Any] | None
    ) -> tuple[dict[str, Any], bool]:
        # A path checked during selection can rotate before this session's
        # turn. Stat and both prefix hashes must use one no-follow descriptor,
        # never an unchecked Path.open even when mapping itself is confined.
        if isinstance(adapter, PiFamilyAdapter):
            root = adapter._agent_dir()
        elif isinstance(adapter, ClaudeAdapter):
            root = claude_root()
        elif isinstance(adapter, CodexAdapter):
            root = codex_root()
        else:
            root = adapter.probe().root
        if root is None:
            raise ValueError("journal_root_unavailable")
        previous = (latest or {}).get("source_fingerprint") or {}
        previous_size = int(previous.get("size") or 0)
        for path in (session.path, *session.alternate_paths):
            try:
                with store.open_source_file(
                    root, *path.parent.relative_to(root).parts, name=path.name
                ) as handle:
                    info = os.fstat(handle.fileno())
                    prefix = store.sha256_stream_prefix(handle, store.FINGERPRINT_PREFIX)
                    head = prefix
                    if latest and previous_size < min(info.st_size, store.FINGERPRINT_PREFIX):
                        handle.seek(0)
                        head = store.sha256_stream_prefix(handle, previous_size)
                    grew = info.st_size >= previous_size and head == previous.get("sha256_prefix")
                    return {
                        "size": info.st_size,
                        "mtime_ns": info.st_mtime_ns,
                        "sha256_prefix": prefix,
                    }, grew
            except FileNotFoundError:
                continue  # Claude may have an alternate job copy.
        raise ValueError("journal_unavailable")

    def _import_antigravity(
        self, adapter: AntigravityAdapter, session: SourceSession, outcome: SessionResult
    ) -> SessionResult:
        manifests = self._existing_manifests(session, adapter.source)
        latest = manifests[0] if manifests else None
        previous = latest.get("source_fingerprint") if latest else None
        old_size = previous.get("size") if isinstance(previous, dict) else None
        old_sha = previous.get("sha256_full") if isinstance(previous, dict) else None
        snapshot = adapter.read_journal_snapshot(
            session,
            previous_size=old_size if type(old_size) is int and isinstance(old_sha, str) else 0,
            check_cancel=self._check_read_cancelled,
        )
        fingerprint = snapshot.fingerprint
        directory: Path | None = None
        # Step IDs survive in-place edits, even beyond a small generic hash.
        # A legacy manifest without the full hash cannot establish safe reuse.
        if latest and old_sha and snapshot.previous_prefix_sha256 == old_sha:
            candidate = Path(str(latest["target_session_dir"]))
            status = latest.get("status")
            if status == "partial":
                directory = candidate
            elif status == "complete":
                target_sha = manifest_store.prefix_sha256(candidate)
                if target_sha is not None and target_sha == latest.get("target_prefix_sha256"):
                    if fingerprint["size"] == old_size:
                        outcome.outcome = "skipped_already_imported"
                        outcome.target_session_id = candidate.name
                        self._carry_missing_blob_warning(latest, outcome.warnings)
                        return outcome
                    directory = candidate
        events = []
        for event in snapshot.events:
            self._check_read_cancelled()
            events.append(event)
        mapped = build_mapped_session(
            events,
            source=adapter.source,
            source_session_id=session.source_id,
            default_created_ts=session.created_ts,
        )
        self._check_read_cancelled()
        if latest and directory is not None:
            transcript = Transcript(directory, read_only=True)
            committed = [row.id for row in transcript.iter_entries()]
            # Even a byte append can backfill a tool result and change the
            # mapping of earlier steps. A target can only extend its row prefix.
            if committed == [row.id for row in mapped.rows[: len(committed)]]:
                return self._resume(
                    adapter,
                    session,
                    latest,
                    directory,
                    fingerprint,
                    outcome,
                    mapped,
                    record_partial=True,
                )
        return self._create(
            adapter,
            session,
            self._allocate_directory(
                adapter.source, session.source_id, force_new=latest is not None
            ),
            fingerprint,
            outcome,
            latest,
            mapped,
            team_keys=snapshot.team_keys,
        )

    def _local_team_identity(self, keys: frozenset[str]) -> tuple[str, str] | None:
        if not keys or "" in keys:
            return None
        from local_operator.teams import TeamRegistry
        from local_operator.types import TeamRegistryRecoveryError

        try:
            # Resolve candidates from metadata only. The checked native bind
            # loads the local definition only for a single unambiguous match.
            teams = TeamRegistry(self.config).list_teams()
        except (OSError, ValueError, TeamRegistryRecoveryError):
            return None
        # Hand-edited rows may collide even though registry writers refuse
        # this. Neither a requested alias nor the persisted name may be ambiguous.
        names: dict[str, tuple[str, str] | None] = {}
        for team in teams:
            for key in (team.name, *team.aliases):
                folded = key.casefold()
                names[folded] = None if folded in names else (team.name, team.id)
        matches = {names.get(key) for key in keys}
        if len(matches) != 1:
            return None
        match = matches.pop()
        return match if match and names.get(match[0].casefold()) == match else None

    def _bind_local_team(self, directory: Path, keys: frozenset[str]) -> None:
        match = self._local_team_identity(keys)
        if match is None:
            return
        from local_operator.network.move_team import recorded_team_restore_id
        from local_operator.resume import bind_session_attachment
        from local_operator.types import TeamRegistryRecoveryError

        # A name-only sidecar is a legacy grant on first open. Bind as a native
        # create instead, then check the ID actually recorded, not just the name:
        # a rename can recycle it even between lookup and bind.
        name, team_id = match
        try:
            if (
                bind_session_attachment(directory, team=name, agent="", root=self.config)
                and recorded_team_restore_id(directory, name) == team_id
                and self._local_team_identity(keys) == match
            ):
                return
        except (OSError, ValueError, TeamRegistryRecoveryError) as error:
            raise _TeamBindingUnavailable from error
        raise _TeamBindingUnavailable

    def _check_read_cancelled(self) -> None:
        if self._cancel.is_set():
            raise _ImportCancelled("import cancelled while reading source")

    def _create(
        self,
        adapter: SourceAdapter,
        session: SourceSession,
        directory: Path,
        fingerprint: dict[str, Any],
        outcome: SessionResult,
        predecessor: dict[str, Any] | None,
        mapped: MappedSession | None = None,
        *,
        team_keys: frozenset[str] = frozenset(),
    ) -> SessionResult:
        target_id = directory.name
        outcome.target_session_id = target_id
        mapped = mapped or self._map(adapter, session)
        # A cancellation or any write failure can land after the target
        # directory exists but before one row is committed. Leaving
        # created_at/title/partial-manifest there advertises an empty session
        # that no listing will ever show. Remove only a directory THIS call
        # created and only while it still has no transcript; a partial import
        # with committed rows keeps its manifest so a resume can continue.
        created_here = not directory.exists()
        if created_here and team_keys:
            # Claim the new directory exclusively before binding. A partial
            # retry must preserve even a deliberate detach.
            directory.mkdir(mode=0o700)
        try:
            if created_here and team_keys:
                self._bind_local_team(directory, team_keys)
            self._materialise_target(directory, session, mapped)
            manifest_store.write_manifest(
                directory,
                self._manifest(
                    source=adapter.source,
                    session=session,
                    directory=directory,
                    fingerprint=fingerprint,
                    mapped=mapped,
                    status="partial",
                    counts=self._counts(mapped),
                    predecessor=predecessor,
                ),
            )
            transcript = Transcript(directory, defer_materialise=True)
            committed = transcript.entry_ids()
            rows = [row for row in mapped.rows if row.id not in committed]
            if rows:
                self._append(transcript, mapped, outcome, rows=rows)
            manifest_store.write_manifest(
                directory,
                self._manifest(
                    source=adapter.source,
                    session=session,
                    directory=directory,
                    fingerprint=fingerprint,
                    mapped=mapped,
                    status="complete",
                    counts=self._counts(mapped),
                    predecessor=predecessor,
                ),
            )
        except Exception as error:
            # ``created_here`` is taken BEFORE the materialise and is
            # ``not directory.exists()``, so a pre-existing session — archived or
            # not — can never reach this removal: its directory exists from the
            # start. The second arm is ``has_transcript`` rather than a stat of the
            # plain name so the "nothing was committed" proof holds for a session
            # whose transcript is an archive (which would otherwise read as empty
            # and be removed).
            from local_operator.session import compression

            if created_here and not compression.has_transcript(directory):
                shutil.rmtree(directory, ignore_errors=True)
                # A refused bind can leave either sidecar behind. Only publish
                # a plain chat from a clean target, without attempting to rebind.
                if isinstance(error, _TeamBindingUnavailable) and not directory.exists():
                    return self._create(
                        adapter, session, directory, fingerprint, outcome, predecessor, mapped
                    )
            raise
        self._apply_stats(outcome, mapped)
        outcome.outcome = "imported"
        self._update_index(adapter.source, session, target_id, fingerprint, outcome)
        return outcome

    def _resume(
        self,
        adapter: SourceAdapter,
        session: SourceSession,
        existing: dict[str, Any],
        directory: Path,
        fingerprint: dict[str, Any],
        outcome: SessionResult,
        mapped: MappedSession,
        *,
        record_partial: bool = False,
    ) -> SessionResult:
        target_id = directory.name
        committed = Transcript(directory).entry_ids()
        new_rows = [row for row in mapped.rows if row.id not in committed]
        if committed:
            self._carry_missing_blob_warning(existing, mapped.warnings)
        outcome.target_session_id = target_id
        if not new_rows:
            manifest_store.write_manifest(
                directory,
                self._manifest(
                    source=adapter.source,
                    session=session,
                    directory=directory,
                    fingerprint=fingerprint,
                    mapped=mapped,
                    status="complete",
                    counts=self._counts(mapped),
                    predecessor=self._carried_predecessor(existing),
                ),
            )
            self._apply_stats(outcome, mapped)
            outcome.outcome = "skipped_already_imported"
            if record_partial:
                # A stopped job may already have committed the final row but
                # not its completed index entry.
                self._update_index(adapter.source, session, target_id, fingerprint, outcome)
            return outcome
        if record_partial:
            # Like first import, an append may stop after one write batch.
            # Persist its verified source before any writes so retry can prove
            # and preserve the prefix already committed to this target.
            manifest_store.write_manifest(
                directory,
                self._manifest(
                    source=adapter.source,
                    session=session,
                    directory=directory,
                    fingerprint=fingerprint,
                    mapped=mapped,
                    status="partial",
                    counts=self._counts(mapped),
                    predecessor=self._carried_predecessor(existing),
                ),
            )
        transcript = Transcript(directory)
        try:
            self._append(transcript, mapped, outcome, rows=new_rows)
            self._apply_stats(outcome, mapped)
            manifest_store.write_manifest(
                directory,
                self._manifest(
                    source=adapter.source,
                    session=session,
                    directory=directory,
                    fingerprint=fingerprint,
                    mapped=mapped,
                    status="complete",
                    counts=self._counts(mapped),
                    predecessor=self._carried_predecessor(existing),
                ),
            )
            outcome.outcome = "resumed"
            self._update_index(adapter.source, session, target_id, fingerprint, outcome)
            return outcome
        finally:
            # A cancelled write can keep the transcript alive on a traceback;
            # do not leave its writer lock held until GC or the next import.
            transcript.close()

    # -- target construction ------------------------------------------------

    def _allocate_directory(self, source: str, source_id: str, *, force_new: bool = False) -> Path:
        sessions = self.config / "sessions"
        sessions.mkdir(parents=True, exist_ok=True, mode=0o700)
        base = target_session_id(source, source_id)
        for attempt in range(100):
            name = base if attempt == 0 else f"{base}-{attempt + 1}"
            directory = sessions / name
            existing = manifest_store.read_manifest(directory)
            if not directory.exists():
                return directory
            if (
                not force_new
                and existing
                and existing.get("source") == source
                and existing.get("source_id") == source_id
                and existing.get("status") in ("partial", "complete")
            ):
                return directory
            if existing is None:
                # A directory we did not create is not ours to resume.
                continue
        raise RuntimeError("could not allocate a target session directory")

    @staticmethod
    def _carry_missing_blob_warning(existing: dict[str, Any], warnings: list[str]) -> None:
        # Manifest warnings are session-level. Even if re-reading the source
        # now finds the blob, we cannot clear the warning when a committed
        # message may still lack that attachment. A fresh target remaps it.
        if (
            IMAGE_BLOB_MISSING in (existing.get("warnings") or ())
            and IMAGE_BLOB_MISSING not in warnings
        ):
            warnings.append(IMAGE_BLOB_MISSING)

    @staticmethod
    def _carried_predecessor(existing: dict[str, Any]) -> dict[str, Any] | None:
        """The predecessor to carry on an in-place update, never self."""
        prior = existing.get("predecessor_target_session_id")
        return {"target_session_id": str(prior)} if prior else None

    def _existing_manifests(self, session: SourceSession, source: str) -> list[dict[str, Any]]:
        """Every target this source session owns, NEWEST first.

        A rotated source or an edited target creates -2, -3, ...; checking only
        the first manifest made every later run allocate another copy. The
        current-state match is chosen by the caller, so this returns the whole
        family (newest first) rather than a single arbitrary member.
        """
        base = target_session_id(source, session.source_id)
        sessions = self.config / "sessions"
        found: list[dict[str, Any]] = []
        for attempt in range(100):
            name = base if attempt == 0 else f"{base}-{attempt + 1}"
            directory = sessions / name
            value = manifest_store.read_manifest(directory)
            if (
                value
                and value.get("source") == source
                and value.get("source_id") == session.source_id
            ):
                value = dict(value)
                value["target_session_id"] = name
                value["target_session_dir"] = str(directory)
                found.append(value)
            if not directory.exists():
                break
        found.reverse()
        return found

    def _option_warnings(self, request: ImportRequest) -> list[ImportWarning]:
        """Surface options this slice cannot apply, instead of ignoring them."""
        warnings: list[ImportWarning] = []
        if request.include_cleared_segments:
            warnings.append(
                ImportWarning(
                    source="",
                    session_id="",
                    code="option_unsupported",
                    message=(
                        "include_cleared_segments is not supported by this slice; "
                        "only each source's active segment is imported"
                    ),
                )
            )

        return warnings

    def _materialise_target(
        self,
        directory: Path,
        session: SourceSession,
        mapped: MappedSession,
    ) -> None:
        from local_operator.resume import stored_session_title, write_session_title

        # A partial retry can re-enter this directory after a local rename.
        # Seed a missing title only; preserve both the name and its history.
        named = directory.exists() and stored_session_title(directory)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        ensure_session_created_at(directory, session.created_ts or 0.0)
        if named:
            return
        native_title = titles.usable_title(mapped.title, session.source_id)
        user_set = bool(native_title) and mapped.title_user_set
        # A full replay can uncover an explicit rename outside the browse sample.
        # Otherwise prefer the sidebar to an older generated transcript title.
        sidebar = titles.usable_title(session.sidebar_title, session.source_id)
        if sidebar and not user_set:
            native_title = sidebar
            user_set = session.sidebar_title_user_set
        title = (
            native_title
            or titles.usable_title(session.title, session.source_id)
            # A discovery topic is only a hint. Prefer the actual active turn
            # after replay has resolved forks, rollbacks and alternate files.
            or titles.topic_title(mapped.first_user_text, session.source_id)
            or session.display_title
        )
        write_session_title(directory, title, user_set=user_set, past_names=[])

    def _manifest(
        self,
        *,
        source: str,
        session: SourceSession,
        directory: Path,
        fingerprint: dict[str, Any],
        mapped: MappedSession,
        status: str,
        counts: dict[str, int],
        predecessor: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "v": 1,
            "source": source,
            "source_id": session.source_id,
            "source_path": str(session.path),
            "alternate_paths": [str(path) for path in session.alternate_paths],
            "fork_parent_source_id": session.fork_parent_source_id,
            "source_fingerprint": fingerprint,
            "source_created_at": session.created_ts,
            "imported_at": time.time(),
            "status": status,
            "active_leaf_source_id": mapped.active_leaf_source_id,
            "active_branch_source_ids": list(mapped.active_branch_source_ids),
            "last_source_offset": fingerprint.get("size", 0),
            "imported_entries": len(mapped.rows),
            "counts": counts,
            "compaction_anchors": mapped.compaction_anchors,
            "cwd": session.cwd,
            "parent_source_session_id": session.parent_source_id,
            "source_kind": session.kind,
            "model_history": mapped.model_history,
            "warnings": [*session.warnings, *mapped.warnings],
            "capture_memory": False,
            "target_prefix_sha256": manifest_store.prefix_sha256(directory),
            "predecessor_target_session_id": (
                str(predecessor.get("target_session_id") or "") or None
                if predecessor is not None
                else None
            ),
        }

    @staticmethod
    def _apply_stats(outcome: SessionResult, mapped: MappedSession) -> None:
        outcome.messages = int(mapped.stats["messages"])
        outcome.tool_calls = int(mapped.stats["tool_calls"])
        outcome.tool_results = int(mapped.stats["tool_results"])
        outcome.compactions = int(mapped.stats["compactions"])
        outcome.redactions = int(mapped.stats["redactions"])
        outcome.skipped = int(mapped.stats["skipped"])
        outcome.warnings.extend(mapped.warnings)

    def _counts(self, mapped: MappedSession) -> dict[str, int]:
        return {
            "messages": mapped.stats["messages"],
            "tool_calls": mapped.stats["tool_calls"],
            "tool_results": mapped.stats["tool_results"],
            "duplicate_results_skipped": mapped.stats.get("duplicate_results", 0),
            "compactions": mapped.stats["compactions"],
            "skipped": mapped.stats["skipped"],
            "redactions": mapped.stats["redactions"],
        }

    def _append(
        self,
        transcript: Transcript,
        mapped: MappedSession,
        outcome: SessionResult,
        *,
        rows: Sequence[Any] | None = None,
    ) -> None:
        selected = list(rows if rows is not None else mapped.rows)
        batch: list[Any] = []
        size = 0

        async def flush() -> None:
            nonlocal batch, size
            if not batch:
                return
            if self._cancel.is_set():
                raise _ImportCancelled("import cancelled between write batches")
            batch_ids = {row.id for row in batch}
            await transcript.append_imported(
                batch,
                messages={key: value for key, value in mapped.messages.items() if key in batch_ids},
            )
            batch = []
            size = 0

        async def run() -> None:
            nonlocal size
            index_by_id = {row.id: index for index, row in enumerate(selected)}
            index = 0
            while index < len(selected):
                end = min(index + BATCH_ROWS, len(selected))
                # Never end a batch before an anchor it references.
                changed = True
                while changed:
                    changed = False
                    for row in selected[index:end]:
                        if row.type != ENTRY_COMPACTION:
                            continue
                        anchor = str(row.payload.get("first_kept_entry_id") or "")
                        position = index_by_id.get(anchor)
                        if position is not None and position >= end:
                            end = position + 1
                            changed = True
                for row in selected[index:end]:
                    batch.append(row)
                    size += len(row.to_json())
                if len(batch) >= BATCH_ROWS or size >= BATCH_BYTES:
                    await flush()
                index = end
            await flush()

        asyncio.run(run())

    def _update_index(
        self,
        source: str,
        session: SourceSession,
        target_id: str,
        fingerprint: dict[str, Any],
        outcome: SessionResult,
    ) -> None:
        index = manifest_store.read_index(self.config)
        sessions = index.setdefault("sessions", {})
        sessions[f"{source}:{session.source_id}"] = {
            "target_session_id": target_id,
            "source": source,
            "source_id": session.source_id,
            "updated_ts": session.updated_ts,
            "fingerprint": fingerprint,
            "outcome": outcome.outcome,
        }
        manifest_store.write_index(self.config, index)

    # -- memory -------------------------------------------------------------

    def _sessions_by_source(
        self, selected: Iterable[tuple[SourceAdapter, SourceSession]]
    ) -> dict[str, list[SourceSession]]:
        grouped: dict[str, list[SourceSession]] = {}
        for adapter, session in selected:
            grouped.setdefault(adapter.source, []).append(session)
        return grouped

    def _read_memory(
        self,
        request: ImportRequest,
        source: str,
        sessions: Sequence[SourceSession],
        warnings: list[ImportWarning],
        *,
        preview: ImportPreview | None = None,
    ) -> list[MemoryRecord]:
        adapter = self.adapters[source]
        if isinstance(adapter, ClaudeAdapter):
            read = adapter.read_memory_with_project_scope(
                sessions, approved=request.claude_project_pins
            )
            warnings.extend(read.warnings)
            if preview is not None:
                preview.claude_project_pins = read.pins
            return read.records
        return adapter.read_memory(sessions)

    def _import_memory(
        self,
        request: ImportRequest,
        selected: Sequence[tuple[SourceAdapter, SourceSession]],
        imported_by_thread: dict[str, dict[str, str]],
        imported_by_cwd: dict[str, dict[str, list[str]]],
        session_dirs: dict[str, Path],
        result: ImportResult,
    ) -> None:
        grouped = self._sessions_by_source(selected)
        if request.claude_project_pins:
            # Report a disappeared Claude cohort without importing legacy
            # memory or touching its ledger when no session remains selected.
            grouped.setdefault("claude", [])
        for source, sessions in grouped.items():
            try:
                records = self._read_memory(request, source, sessions, result.warnings)
                if not sessions and not records:
                    continue
                outcome = memory_import.import_memory(
                    self.config,
                    source,
                    records,
                    target_by_thread=imported_by_thread.get(source, {}),
                    target_by_cwd=imported_by_cwd.get(source, {}),
                    session_dirs=session_dirs,
                    importing_session_id=self.importing_session_id,
                    include_instructions=request.include_instructions,
                    memory_status=request.memory_status,
                )
            except Exception as exc:  # noqa: BLE001 - memory never fails a conversation import
                result.warnings.append(
                    ImportWarning(
                        source=source,
                        session_id="",
                        code="memory_import_failed",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            result.memory_imported += outcome.imported
            result.memory_skipped += outcome.skipped
            if outcome.review_path:
                result.memory_review_path = outcome.review_path
                result.memory_review_paths[source] = outcome.review_path
            if outcome.instruction_path:
                if not result.instruction_review_path:
                    result.instruction_review_path = outcome.instruction_path
                result.instruction_review_paths[source] = outcome.instruction_path
            for warning in outcome.warnings:
                result.warnings.append(
                    ImportWarning(
                        source=source,
                        session_id="",
                        code="memory_notice",
                        message=warning,
                    )
                )
