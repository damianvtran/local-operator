"""What the inbox shows: ``notify`` items plus the open asks agents are blocked on.

``docs/design/notifications-inbox.md`` §2. Every surface (desktop routes, and
later the relay and the TUI page) reads through these functions, so one item
has one shape everywhere (§2.2) and one set of rules for read and dismiss
(§2.3).

TWO SOURCES, NEVER COPIED. ``notify`` rows live in ``notifications.db``; open
asks stay in the ask queue's own derived index (``asks/store.py``) and are read
from it at request time. The store keeps only a reel-side READ mark for an ask
(``ref_state``), never a copy of the ask, because the queue owns its record:
settled asks leave the reel entirely (decision D1) and appear only in an item's
detail under "this conversation's asks".

AN OPEN ASK IS NEVER DISMISSED THROUGH THE REEL. A reel dismiss on an ask id is
refused with ``skipped: live_ask``; settling an ask goes through the existing
reasoned "Dismiss ask…" doors, which tell the agent (§2.3). Nothing in this
module writes the ask log.

Import-light by design: the asks store and the project registry are imported
inside the functions that need them, so the desktop feed's count read never
pays for the project registry. The registry, once built, is reused process-wide
and refreshed off the request thread (:func:`shared_project_registry`); open
asks are read ONCE per request and the rows handed to every helper that needs
them.
"""

from __future__ import annotations

import logging
import os
import stat as _stat
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from local_operator.notifications.store import (
    ASK_REF_PREFIX,
    NotificationStore,
    ask_ref,
    excerpt,
    parse_ask_ref,
)

logger = logging.getLogger(__name__)

#: An open ask's reel priority. It is the agent blocked on the operator, which
#: is the highest-priority thing the inbox can hold (§2.2).
ASK_PRIORITY = "high"

LIST_LIMIT_MAX = 100
LIST_LIMIT_DEFAULT = 50


def open_asks(
    config_dir: Path | str,
    *,
    lapsed_visible_ms: int | None = None,
    unreadable: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Every OPEN ask across sessions, newest first, from the derived index.

    Only ``OUTSTANDING_STATUSES`` (open): a settled ask is not pending (D1).
    The index re-derives a past-deadline ``open`` as ``timed_out``, so a
    stopped runtime's stale row never reads as waiting here either.
    """
    from local_operator.asks import store as ask_store

    kwargs: dict[str, Any] = {}
    if lapsed_visible_ms is not None:
        kwargs["lapsed_visible_ms"] = lapsed_visible_ms
    if unreadable is not None:
        kwargs["unreadable"] = unreadable
    rows = ask_store.index_asks(
        config_dir,
        include_orphans=True,
        open_only=True,
        copy_rows=False,
        **kwargs,
    )
    # One sessions root for the whole filter: building ``session_dir`` per row
    # constructed Path objects per open ask on this polled read path.
    sessions_root = os.path.join(os.fspath(config_dir), ask_store.SESSIONS_DIRNAME)
    return [
        row
        for row in rows
        if ask_store.is_outstanding(row.get("status"))
        and _owner_present_or_gone(row, sessions_root, config_dir)
    ]


def _owner_present_or_gone(
    row: Mapping[str, Any], sessions_root: str, config_dir: Path | str
) -> bool:
    """Keep an ask whose conversation is here, or PROVABLY deleted; drop the rest.

    WHY (orphan-ask review round 1, Q-U1). The index reader used to unlink an
    entry the moment its session directory was missing, so a deleted
    conversation's ask left the list (and its detail 404'd) before any surface
    could label it "Conversation deleted" -- the operator could not tell why a
    question had vanished. It is now listed, flagged by ``ask_item``, and
    actionable (Dismiss/Decline settle locally on the answers route) until it is
    settled or the orphan sweep removes it. A missing directory that is NOT
    provably gone (a hand-off, a conversation moved to another device) is
    hidden exactly as before: it is not this device's question to show, and
    "deleted" would be false. The verdict is the shared ``session_gone``.
    """
    session_id = str(row.get("session_id") or "")
    # ``session_id`` is an index filename stem, never a path with a separator.
    if os.path.isdir(os.path.join(sessions_root, session_id)):
        return True
    from local_operator.asks.orphans import session_gone

    try:
        return session_gone(config_dir, session_id)
    except Exception:  # noqa: BLE001 -- unknown hides it, as before this change
        logger.debug("notifications: orphan verdict unavailable", exc_info=True)
        return False


def _ask_dismissible(row: Mapping[str, Any]) -> bool:
    """Whether the reasoned "Dismiss ask…" flow may be offered for this ask.

    Calls the queue's own verdict (``asks/render.py`` ``dismiss_refusal``): a
    relayed or Team-Bridge-mirrored open ask is refused there, so it is refused
    here, and no second rule is written.
    """
    try:
        from local_operator.asks.render import dismiss_refusal

        return dismiss_refusal(row) == ""
    except Exception:  # noqa: BLE001 — unknown is "do not offer"
        logger.debug("notifications: dismiss verdict unavailable", exc_info=True)
        return False


def first_question(row: Mapping[str, Any]) -> str:
    """An ask record's first question text — the ONE reader every surface uses.

    Public because the TUI detail reads the same raw ask records the reel row
    is built from, and a second reader would be a second guess at the shape.
    """
    for question in row.get("questions") or ():
        if isinstance(question, Mapping):
            text = str(question.get("question") or question.get("header") or "").strip()
            if text:
                return text
    return ""


def origin_label(directory: Path) -> str:
    """The task ``label`` a delegated session's ``origin.json`` records, or ``""``.

    Tolerant like every other reader of that marker (``resume.session_origin``):
    a truncated or hand-edited file is "no label", never a failed list request.
    Only HIDDEN origins carry a label; a user session's marker (or its absence)
    yields ``""`` and the stored title stays the only name.
    """
    import json

    try:
        raw = (directory / "origin.json").read_text(encoding="utf-8", errors="replace")
        payload = json.loads(raw)
    except (OSError, ValueError):
        return ""
    if not isinstance(payload, dict):
        return ""
    label = payload.get("label")
    return label.strip() if isinstance(label, str) else ""


def is_remote_key(key: str) -> bool:
    """Whether a ``notify`` row mirrors ANOTHER device's conversation.

    The peer forwarders (``remote_attention``: ``remote-done``/``remote-notice``/
    ``remote-ask:``; ``remote_park``: ``remote-gate``) file rows under the PEER's
    session id, which never has a directory on this device. Such a row is not an
    orphan, so neither the ``conversation_deleted`` flag nor the orphan sweep may
    judge it by the local ``sessions/`` directory. Every one of those key
    families starts ``remote-``, and no local writer uses that prefix.
    """
    return key.startswith("remote-")


class SessionFacts:
    """Session title / live / agent facts, read once per session per request.

    Titles prefer the LIVE stored title (a rename after the item was raised
    should show) and fall back to the snapshot the item recorded. ``live`` is
    the liveness marker probe the cold ask door uses (``resume.live_runtime_pid``),
    which reads one small file and never dials a runtime.

    ``live_state`` is contract §5's name for that fact, in core's own vocabulary
    (``session/catalog.py::live_state_from_flags``: ``busy``, ``idle``,
    ``attached``, ``wedged``, or ``""`` for a cold row). A COLD READER CAN HONESTLY
    SAY ONLY ONE OF THEM: the marker proves a runtime is resident, which is
    ``idle``; ``busy``/``attached``/``wedged`` need the registry record this path
    deliberately does not walk (it runs on a list request). So a live session
    reports ``idle`` and a cold one ``""``, and no value here over-claims. ``live``
    stays beside it because a renderer branching on a boolean should not parse a
    token to get one.
    """

    def __init__(self, config_dir: Path | str) -> None:
        self.config_dir = Path(config_dir)
        self._cache: dict[str, dict[str, Any]] = {}

    def get(
        self, session_id: str, *, fallback_title: str = "", agent_id: str = ""
    ) -> dict[str, Any]:
        cached = self._cache.get(session_id)
        if cached is None:
            title = ""
            live = False
            cwd = ""
            # ``None`` = unknown (the probe raised), never claimed as deleted.
            exists: bool | None = None
            try:
                from local_operator.resume import live_runtime_pid, stored_session_title

                directory = self.config_dir / "sessions" / session_id
                exists = bool(session_id) and directory.is_dir()
                if exists:
                    # A DELEGATED run (subagent, background) never gets a stored
                    # title: nobody renames it and the first-turn titler is a
                    # user-session feature. Its origin marker DOES carry the task
                    # label the parent gave it ("Core relay patch release
                    # window"), which is the only human name such a row has --
                    # without it the desktop painted "Untitled conversation" on a
                    # subagent's ask (operator report, ask a-00ac, 2026-11-24).
                    title = stored_session_title(directory) or origin_label(directory)
                    # THE WORKSPACE DIRECTORY BELONGS ON THE SESSION BLOCK (R3-1).
                    # Every surface already receives this block, and a row with no
                    # stored title has nothing else to name it but the bare session
                    # id — the TUI fell back to `row["cwd"]`, which a notify row
                    # never carried, so the fallback could not fire on a real row.
                    # Resolved HERE, where the directory is already in hand.
                    from local_operator.session_files.service import session_cwd

                    cwd = session_cwd(self.config_dir, session_id, directory)
                live = live_runtime_pid(self.config_dir, session_id) is not None
            except Exception:  # noqa: BLE001 — chrome; the snapshot title stands in
                logger.debug("notifications: session facts unavailable", exc_info=True)
            cached = {"title": title, "live": live, "cwd": cwd, "exists": exists}
            self._cache[session_id] = cached
        return {
            "id": session_id,
            "title": cached["title"] or fallback_title,
            "agent_id": agent_id,
            "live": bool(cached["live"]),
            "live_state": "idle" if cached["live"] else "",
            # ADDED KEY, never a default: a session with no recorded directory
            # omits it, so a reader's own fallback (the id) still applies and no
            # consumer has to disbelieve an empty string.
            **({"cwd": cached["cwd"]} if cached.get("cwd") else {}),
        }

    def deleted(self, session_id: str) -> bool:
        """Whether this row's owning conversation is PROVABLY gone from this device.

        True only when the directory probe ran and found nothing; an unknown
        (the probe raised) is not a deletion. Callers must not ask this of a
        peer-mirrored row (:func:`is_remote_key`): its session never lives here.
        """
        from local_operator.asks.orphans import is_conversation_id

        if not is_conversation_id(session_id):
            # A machine-level row ("") or a fixed pseudo-session
            # (``network-credentials``) never had a conversation to lose.
            return False
        self.get(session_id)
        cached = self._cache[session_id]
        if cached.get("exists") is not False:
            return False
        if "gone" not in cached:
            # No directory is not yet a deletion: a conversation mid-hand-off or
            # MOVED to another device (still in the peer listing this process
            # holds) is reachable, and saying "deleted" about it would be false.
            # The same verdict the orphan sweep acts on, so the flag and the
            # sweep can never disagree.
            from local_operator.asks.orphans import session_gone

            try:
                cached["gone"] = session_gone(self.config_dir, session_id)
            except Exception:  # noqa: BLE001 -- unknown is "not deleted"
                cached["gone"] = False
        return bool(cached["gone"])


#: Process-wide project snapshot per config dir. WHY: building a
#: ``ProjectRegistry`` parses every ``projects/*.json`` (902 rows here:
#: 1.6-2.3 s), and every list, detail and count request used to build a fresh
#: one through :class:`ProjectFacts`, so opening the inbox or clicking between
#: items paid that parse each time.
#:
#: SERVE THE SNAPSHOT, REFRESH OFF THE REQUEST THREAD (PR #3921 QA round 1,
#: Q1). Reusing the registry was not enough on its own: its own
#: ``_refresh_if_needed`` re-stats every row file on the first read after its
#: 5 s interval, so a detail clicked after reading the previous one for >5 s
#: paid 126-324 ms on the request thread (90-100 ms of it the re-stat alone,
#: measured on a 905-file copy). A request now reads an immutable tuple of
#: ``Project`` rows with no lock and no re-stat; one daemon refresher per
#: config dir re-reads the store and swaps the tuple in. The ONLY scan a
#: request ever waits on is the first build, when no snapshot exists yet (and
#: ``lop serve`` warms that at startup: :func:`warm_shared_project_registry`).
#:
#: STALENESS BOUND (the invariant this rests on). The refresher wakes every
#: ``_REFRESH_TICK_S`` and, while the inbox is in use (a read within
#: ``_ACTIVE_WINDOW_S``), reloads when ``projects/``'s mtime moved (every core
#: publish is temp-write + ``os.replace``, which moves it) or the registry's
#: own interval elapsed (an in-place rewrite never moves the directory; no core
#: writer does one). A read that itself sees the directory moved or the
#: interval elapsed wakes the refresher at once. So, while reads are active, a
#: publish is served within ``_REFRESH_TICK_S`` + one refresh, and an in-place
#: rewrite within the 5 s interval + ``_REFRESH_TICK_S`` + one refresh. After
#: ``_ACTIVE_WINDOW_S`` of no reads the refresher stops scanning (no standing
#: cost on an idle daemon); the first read after that serves the last
#: snapshot ONCE while it wakes the refresh, and the reads after it are fresh.
#: The rows are related-project CONTEXT on an inbox item, never the item, so
#: one stale answer bounded like this is the trade for a click that never pays
#: a re-stat.
#:
#: A ``Project`` is never mutated by a reload (``ProjectRegistry._load``
#: replaces its dicts), so a reader holding an old tuple holds valid rows.
_REFRESH_TICK_S = 5.0
_ACTIVE_WINDOW_S = 60.0
#: Calm in-place fallback sweep interval when ``projects/`` directory mtime has
#: not moved. Every core writer persists via atomic temp + ``os.replace`` (which
#: bumps ``dir_mtime``) and calls :meth:`SharedProjectRegistry.invalidate`, so
#: steady reads pay 1 ``os.stat(projects_dir)`` instead of scanning thousands of
#: row files on every request or 1 Hz background tick.
_INPLACE_FALLBACK_TTL_S = 30.0


class SharedProjectRegistry:
    """One config dir's project snapshot, refreshed by a single-flight thread.

    Built synchronously (the one scan a caller may wait on); a construction
    failure raises and is not cached by :func:`shared_project_registry`.
    :meth:`close` stops the refresher (eviction, tests).
    """

    def __init__(self, config_dir: Path | str) -> None:
        from local_operator import projects as projects_mod

        self.config_dir = Path(config_dir)
        self._projects_dir = self.config_dir / "projects"
        self._reload_lock = threading.Lock()
        # Monotonic invalidation generations: ``invalidate()`` advances
        # ``_invalidate_gen`` and ``_reload()`` advances ``_completed_gen``
        # ONLY AFTER ``self._registry.refresh()`` and all snapshot fields are
        # committed. A concurrent ``registry_for_read()`` therefore never slips
        # past an in-flight background reload and observes stale or empty rows.
        self._gen_lock = threading.Lock()
        self._invalidate_gen = 0
        self._completed_gen = 0
        dir_sig = self._dir_sig()
        row_sigs = self._scan_row_sigs()
        self._snapshot_max_rows = int(getattr(projects_mod, "_MAX_ROWS", 0))
        # Use ``lite=True`` so the long-lived shared registry omits nested
        # ``updates``/``attachments`` Pydantic sub-models (saving tens of
        # thousands of GC-tracked sets and >100 MB RAM on large stores) while
        # retaining joined update search text and hydrating full rows on
        # ``get_project`` / ``get_project_by_name`` / mutations.
        self._registry = projects_mod.ProjectRegistry(self.config_dir, lazy=True, lite=True)
        self._registry._load(pre_scanned=row_sigs)
        self._interval = float(getattr(self._registry, "_refresh_interval", 5.0))
        rows = tuple(self._registry.list_projects())
        #: Pre-sorted ``session_id -> tuple[Project, ...]`` index replaced
        #: atomically alongside ``_snapshot`` so :meth:`projects_for_session`
        #: is an O(1) dict lookup instead of scanning all projects.
        self._by_session: dict[str, tuple[Any, ...]] = projects_mod._build_by_session(rows)
        #: ``(rows, (mtime_ns, ctime_ns) taken BEFORE the load, monotonic load time)``,
        #: replaced whole so a reader never sees it torn. Both mtime and ctime
        #: are captured so ``chmod`` recovery (``0o000 -> 0o700``) moves the
        #: directory signature immediately.
        loaded_at = time.monotonic()
        self._snapshot: tuple[tuple[Any, ...], tuple[int, int] | None, float] = (
            rows,
            dir_sig,
            loaded_at,
        )
        self._row_sigs = row_sigs
        self._row_sig_by_name: dict[str, tuple[str, int, int, int, int]] = (
            {item[0]: item for item in row_sigs} if row_sigs is not None else {}
        )
        #: Stat signatures of any rows refused by the last load (e.g. a
        #: transient torn ``write_text()`` truncate). Checked cheaply via
        #: per-file ``stat()`` so torn reads self-heal immediately on the next
        #: read without rescanning all project files on a persistently corrupt
        #: row.
        self._refused_sigs: tuple[tuple[str, int, int, int, int], ...] = self._compute_refused_sigs(
            row_sigs, self._snapshot_max_rows
        )
        self._refused_rechecked = False
        self._last_full_scan = loaded_at
        self._last_read = loaded_at
        self._wake = threading.Event()
        self._stop = threading.Event()
        #: Counts completed background reloads (tests wait on it; it is also
        #: how a reader can tell a refresh happened without timing it).
        self.refreshes = 0
        self._thread = threading.Thread(
            target=self._run, name="lop-inbox-projects-refresh", daemon=True
        )
        self._thread.start()

    def _dir_sig(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self._projects_dir)
            return (st.st_mtime_ns, st.st_ctime_ns)
        except OSError:
            return None

    def _dir_mtime(self) -> int | None:
        sig = self._dir_sig()
        return sig[0] if sig is not None else None

    def _scan_row_sigs(self) -> tuple[tuple[str, int, int, int, int], ...] | None:
        """Stat signature of every regular ``projects/*.json`` file without creating anything.

        Returns ``None`` when ``projects/`` is absent or unreadable so callers
        can distinguish an empty directory from an ``OSError`` and let
        ``ProjectRegistry._load`` populate ``_load_error`` accurately.
        """
        entries: list[tuple[str, int, int, int, int]] = []
        try:
            with os.scandir(self._projects_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or not name.endswith(".json"):
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if not _stat.S_ISREG(info.st_mode):
                        continue
                    entries.append(
                        (name, info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
                    )
        except OSError:
            return None
        entries.sort(key=lambda item: item[0])
        return tuple(entries)

    @property
    def _invalidated(self) -> bool:
        return self._completed_gen < self._invalidate_gen

    @_invalidated.setter
    def _invalidated(self, value: bool) -> None:
        with self._gen_lock:
            if value:
                self._invalidate_gen += 1
            else:
                self._completed_gen = self._invalidate_gen

    def _has_refused_rows(self) -> bool:
        counts = getattr(self._registry, "_counts", None)
        return bool(counts is not None and getattr(counts, "refused", 0) > 0)

    def _compute_refused_sigs(
        self,
        row_sigs: tuple[tuple[str, int, int, int, int], ...] | None,
        max_rows: int,
    ) -> tuple[tuple[str, int, int, int, int], ...]:
        if not self._has_refused_rows() or not row_sigs:
            return ()
        row_cache = getattr(self._registry, "_row_cache", None)
        if not isinstance(row_cache, dict):
            return ()
        page_sigs = (
            sorted(row_sigs, key=lambda item: (-item[1], item[0]))[:max_rows]
            if max_rows > 0 and len(row_sigs) > max_rows
            else row_sigs
        )
        return tuple(item for item in page_sigs if item[0] not in row_cache)

    def _refused_files_changed(self) -> bool:
        """Return ``True`` when a transient torn read needs a retry or a refused file moved."""
        if not self._has_refused_rows():
            return False
        if not self._refused_rechecked:
            return True
        refused_sigs = self._refused_sigs
        if not refused_sigs:
            return False
        for name, mtime_ns, ctime_ns, size, ino in refused_sigs:
            try:
                st = os.stat(self._projects_dir / name)
            except OSError:
                return True
            if (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino) != (
                mtime_ns,
                ctime_ns,
                size,
                ino,
            ):
                return True
        return False

    def _due(self, now: float) -> bool:
        if (
            self._completed_gen < self._invalidate_gen
            or getattr(self._registry, "_load_error", None) is not None
            or self._refused_files_changed()
        ):
            return True
        _rows, dir_sig, loaded_at = self._snapshot
        if self._dir_sig() != dir_sig:
            return True
        fallback_interval = max(self._interval, _INPLACE_FALLBACK_TTL_S)
        return now - loaded_at > fallback_interval

    def invalidate(self) -> None:
        """Mark the shared snapshot dirty and wake the background refresher."""
        with self._gen_lock:
            self._invalidate_gen += 1
        self._wake.set()

    def registry_for_read(self, *, force_scan: bool = False) -> Any:
        """Return the warmed ``ProjectRegistry`` after validating against disk.

        Used by ``/v1/desktop/projects*`` routes so warm reads reuse the
        registry's stat-keyed ``_row_cache`` (zero fresh ``ProjectRegistry``
        constructions and zero JSON parses for unchanged rows). On the hot path
        when ``projects/`` ``(mtime_ns, ctime_ns)`` is unchanged, ``_load_error``
        is ``None``, ``_row_sigs`` is populated, and ``_MAX_ROWS`` has not
        moved, trusts the directory signature (1 ``stat()``, 0 ``os.scandir``/
        ``lstat`` walks) until :data:`_INPLACE_FALLBACK_TTL_S` elapses or
        ``force_scan=True`` is requested. Atomic core writes, ``chmod``
        recovery, transient torn reads, and ``invalidate()`` are observed
        immediately. Creates nothing when ``projects/`` does not exist.
        """
        from local_operator import projects as projects_mod

        now = time.monotonic()
        self._last_read = now
        target_gen = self._invalidate_gen
        has_error = getattr(self._registry, "_load_error", None) is not None
        refused_changed = self._refused_files_changed()
        if self._completed_gen < target_gen or has_error or refused_changed:
            self._reload(
                required_gen=None if (has_error or refused_changed) else target_gen,
            )
            return self._registry
        current_dir_sig = self._dir_sig()
        if current_dir_sig != self._snapshot[1]:
            self._reload()
        elif current_dir_sig is not None:
            if (
                self._row_sigs is None
                or int(getattr(projects_mod, "_MAX_ROWS", 0)) != self._snapshot_max_rows
            ):
                self._reload()
            elif force_scan or (now - self._last_full_scan) >= _INPLACE_FALLBACK_TTL_S:
                scanned = self._scan_row_sigs()
                self._last_full_scan = now
                if scanned != self._row_sigs:
                    self._reload(pre_scanned=scanned, pre_dir_sig=current_dir_sig)
        return self._registry

    def project_for_read(self, key: str) -> tuple[Any, Any | None]:
        """Resolve one full project for ``GET /v1/desktop/projects/{key}`` without a full dir scan.

        When ``key`` is id-shaped, stat-validates only ``projects/{key}.json``
        via the registry's bounded full-detail LRU (1 syscall instead of
        scanning all project files). If that file's stat moved relative to the
        shared listing snapshot (e.g. an external in-place edit that did not
        bump ``projects/`` dir mtime), marks the shared snapshot dirty so
        subsequent ``registry_for_read()`` calls remain coherent with this
        detail read. Falls back to :meth:`registry_for_read` for name lookups or
        missing ids (so 404s get fresh nearest-name hints).
        """
        from local_operator import projects as projects_mod

        self._last_read = time.monotonic()
        if key and key not in {".", ".."} and projects_mod._ID_RE.fullmatch(key):
            found = self._registry._read_full_project_cached(key)
            if found is not None:
                filename = f"{key}.json"
                try:
                    info = os.stat(self._projects_dir / filename)
                    file_sig: tuple[str, int, int, int, int] | None = (
                        filename,
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                        info.st_size,
                        info.st_ino,
                    )
                except OSError:
                    file_sig = None
                if (
                    file_sig is None
                    or self._row_sig_by_name.get(filename) != file_sig
                    or any(item[0] == filename for item in self._refused_sigs)
                ):
                    self.invalidate()
                return self._registry, found
        registry = self.registry_for_read()
        try:
            return registry, registry.get_project(key)
        except (KeyError, ValueError):
            return registry, registry.get_project_by_name(key)

    def projects_for_session(self, session_id: str) -> list[Any]:
        """The snapshot's rows linked to ``session_id`` — O(1) dict lookup, never a scan.

        Same membership and order as ``ProjectRegistry.projects_for_session``
        (``sessions`` or ``coordination_sessions``, by casefolded name). The
        staleness probe is ONE ``stat`` of the directory.
        """
        now = time.monotonic()
        self._last_read = now
        by_session = self._by_session
        if self._due(now):
            self._wake.set()
        return list(by_session.get(session_id, ()))

    def _reload(
        self,
        *,
        pre_scanned: tuple[tuple[str, int, int, int, int], ...] | None = None,
        pre_dir_sig: tuple[int, int] | None = None,
        required_gen: int | None = None,
    ) -> None:
        from local_operator import projects as projects_mod

        with self._reload_lock:
            if (
                required_gen is not None
                and self._completed_gen >= required_gen
                and getattr(self._registry, "_load_error", None) is None
                and not self._refused_files_changed()
            ):
                # An in-flight reload we waited on already satisfied
                # ``required_gen`` cleanly; avoid a redundant rescan.
                return
            # Capture the invalidation generation BEFORE reading disk, and only
            # advance ``_completed_gen`` AFTER ``refresh()`` and all snapshot
            # fields are committed. Any invalidation arriving mid-reload leaves
            # ``_completed_gen < _invalidate_gen`` so a follow-up reload runs,
            # and any concurrent reader waits on ``_reload_lock`` instead of
            # observing the pre-reload snapshot.
            target_gen = self._invalidate_gen
            was_invalidated = self._completed_gen < target_gen
            dir_sig = self._dir_sig()
            if pre_scanned is not None and dir_sig == pre_dir_sig:
                row_sigs: tuple[tuple[str, int, int, int, int], ...] | None = pre_scanned
            else:
                row_sigs = self._scan_row_sigs()
            max_rows = int(getattr(projects_mod, "_MAX_ROWS", 0))
            if (
                not was_invalidated
                and getattr(self._registry, "_load_error", None) is None
                and not self._refused_files_changed()
                and dir_sig == self._snapshot[1]
                and max_rows == self._snapshot_max_rows
                and row_sigs == self._row_sigs
            ):
                # Nothing on disk changed (including st_ctime_ns for chmod repairs):
                # advance the refresh clock without forcing ProjectRegistry.refresh().
                scanned_at = time.monotonic()
                self._snapshot = (self._snapshot[0], dir_sig, scanned_at)
                self._last_full_scan = scanned_at
                with self._gen_lock:
                    if target_gen > self._completed_gen:
                        self._completed_gen = target_gen
                return
            try:
                # Stage the single scan we already took so ``refresh()`` does
                # not re-scan ``projects/`` a third time while preserving the
                # zero-argument ``refresh()`` call contract for tests.
                if row_sigs is not None:
                    self._registry.stage_row_sigs(row_sigs)
                self._registry.refresh()
            except Exception:
                with self._gen_lock:
                    self._invalidate_gen = max(self._invalidate_gen, target_gen + 1)
                raise
            finally:
                self._registry.stage_row_sigs(None)
            rows = tuple(self._registry.list_projects())
            self._by_session = projects_mod._build_by_session(rows)
            scanned_at = time.monotonic()
            prev_row_sigs = self._row_sigs
            prev_refused_sigs = self._refused_sigs
            self._snapshot = (rows, dir_sig, scanned_at)
            self._row_sigs = row_sigs
            self._row_sig_by_name = (
                {item[0]: item for item in row_sigs} if row_sigs is not None else {}
            )
            if self._has_refused_rows():
                new_refused_sigs = self._compute_refused_sigs(row_sigs, max_rows)
                self._refused_sigs = new_refused_sigs
                self._refused_rechecked = (
                    row_sigs == prev_row_sigs and new_refused_sigs == prev_refused_sigs
                )
            else:
                self._refused_sigs = ()
                self._refused_rechecked = False
            self._last_full_scan = scanned_at
            self._snapshot_max_rows = max_rows
            self.refreshes += 1
            with self._gen_lock:
                if target_gen > self._completed_gen:
                    self._completed_gen = target_gen

    def _run(self) -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        while not self._stop.is_set():
            woken = self._wake.wait(_REFRESH_TICK_S)
            if self._stop.is_set():
                return
            self._wake.clear()
            now = time.monotonic()
            # Idle daemon: no standing scan. A woken read already proved use.
            if not woken and now - self._last_read > _ACTIVE_WINDOW_S:
                continue
            # Single-flight: only this thread reloads, and only when the
            # snapshot is actually behind (a burst of reads sets the event
            # many times but costs one reload).
            if not self._due(now):
                continue
            try:
                self._reload()
            except Exception:  # noqa: BLE001 — keep serving the last snapshot
                logger.debug("notifications: project refresh failed", exc_info=True)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()


_SHARED_REGISTRIES: dict[str, SharedProjectRegistry] = {}
_SHARED_REGISTRIES_LOCK = threading.Lock()
#: Bounded because tests and multi-root callers each mint a key.
_SHARED_REGISTRIES_MAX = 8


def shared_project_registry(config_dir: Path | str) -> SharedProjectRegistry:
    """The process-wide project snapshot for ``config_dir``.

    Built on first use and kept; a construction failure raises to the caller
    and is NOT cached, so a store repaired later is picked up by the next read.
    """
    key = str(Path(config_dir))
    with _SHARED_REGISTRIES_LOCK:
        entry = _SHARED_REGISTRIES.get(key)
        if entry is None:
            entry = SharedProjectRegistry(config_dir)
            while len(_SHARED_REGISTRIES) >= _SHARED_REGISTRIES_MAX:
                _SHARED_REGISTRIES.pop(next(iter(_SHARED_REGISTRIES))).close()
            _SHARED_REGISTRIES[key] = entry
        return entry


def invalidate_shared_project_registry(config_dir: Path | str) -> None:
    """Invalidate ``config_dir``'s cached shared project registry if present.

    Does not construct a registry when none is cached for ``config_dir``.
    """
    key = str(Path(config_dir))
    with _SHARED_REGISTRIES_LOCK:
        entry = _SHARED_REGISTRIES.get(key)
    if entry is not None:
        entry.invalidate()


def warm_shared_project_registry(config_dir: Path | str) -> threading.Thread:
    """Build ``config_dir``'s snapshot in a daemon thread (``lop serve`` startup).

    WHY (PR #3921 review R1-1 / QA Q2): the first inbox request after a server
    start otherwise pays the whole cold parse (2.9 s measured) inside the click
    that opened Notifications. Fire-and-forget: startup never waits on it, and
    a failure is only logged — it is not cached, so the first request retries
    the build lazily, exactly as it would without the warm.
    """

    def _warm() -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        try:
            shared_project_registry(config_dir)
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("notifications: project registry warm failed", exc_info=True)

    thread = threading.Thread(target=_warm, name="lop-inbox-projects-warm", daemon=True)
    thread.start()
    return thread


class ProjectFacts:
    """``projects_for_session`` per request, over the SHARED snapshot (§2.2).

    The per-session answer is memoized for this request only (a list page names
    the same session many times); the rows behind it come from the
    process-wide :func:`shared_project_registry`, never built per request.
    ``registry`` lets a caller (or a test) pass its own ``ProjectRegistry``,
    which is then read directly (a private registry is not shared across
    threads).
    """

    def __init__(self, config_dir: Path | str, registry: Any = None) -> None:
        self.config_dir = Path(config_dir)
        self._registry: Any = registry
        self._failed = False
        self._cache: dict[str, list[dict[str, Any]]] = {}

    def get(self, session_id: str) -> list[dict[str, Any]]:
        if session_id in self._cache:
            return self._cache[session_id]
        rows: list[dict[str, Any]] = []
        if not self._failed:
            try:
                if self._registry is None:
                    self._registry = shared_project_registry(self.config_dir)
                projects = self._registry.projects_for_session(session_id)
                for project in projects:
                    rows.append(
                        {
                            "key": project.name,
                            "name": project.title or project.name,
                            "status": project.status,
                        }
                    )
            except Exception:  # noqa: BLE001 — related projects are context, not the item
                self._failed = True
                logger.debug("notifications: project registry unavailable", exc_info=True)
        self._cache[session_id] = rows
        return rows


def notify_item(
    row: Mapping[str, Any],
    sessions: SessionFacts,
    projects: ProjectFacts,
    *,
    receipt_only: bool = False,
) -> dict[str, Any]:
    """One ``notify`` row in the normalized §2.2 shape."""
    session_id = str(row.get("session_id") or "")
    read = bool(row.get("read"))
    dismissed = bool(row.get("dismissed"))
    return {
        "id": str(row["id"]),
        "source": "notify",
        "priority": str(row.get("priority") or "normal"),
        "title": str(row.get("title") or ""),
        "excerpt": excerpt(str(row.get("body_md") or "")),
        "created_at": int(row.get("created_at") or 0),
        "updated_at": int(row.get("updated_at") or 0),
        "seq": int(row.get("seq") or 0),
        "revision": int(row.get("revision") or 1),
        "read": read,
        "read_via": row.get("read_via") if read else None,
        # WHICH surface produced an ``in_view`` read (D11). The desktop, the TUI
        # and the phone all record ``in_view``; this is the provenance that says
        # which of them the evidence came from.
        "read_surface": row.get("read_surface") if read else None,
        "dismissed": dismissed,
        "repeat_count": int(row.get("repeat_count") or 1),
        "key": str(row.get("key") or ""),
        "anchor_id": str(row.get("anchor_id") or ""),
        "session": (
            {
                "id": session_id,
                "title": str(row.get("session_title") or ""),
                "agent_id": "",
                "live": False,
                "live_state": "",
            }
            if receipt_only
            else sessions.get(
                session_id,
                fallback_title=str(row.get("session_title") or ""),
                agent_id=str(row.get("agent_id") or ""),
            )
        ),
        "projects": [] if receipt_only else projects.get(session_id),
        "ask": None,
        "actions": {"dismiss": not dismissed, "answer": False, "read": True},
        # ADDED KEY, present only when true (shared wire contract with the
        # desktop UI): the row's conversation no longer exists on this device,
        # so the renderer says "conversation deleted" instead of offering a link
        # to nowhere. A peer-mirrored row is never judged by the local store.
        **(
            {"conversation_deleted": True}
            if not is_remote_key(str(row.get("key") or "")) and sessions.deleted(session_id)
            else {}
        ),
    }


def ask_item(
    row: Mapping[str, Any],
    marks: Mapping[str, Mapping[str, Any]],
    sessions: SessionFacts,
    projects: ProjectFacts,
) -> dict[str, Any]:
    """One OPEN ask in the normalized shape. ``revision`` is always 1 (§2.2)."""
    session_id = str(row.get("session_id") or "")
    ask_id = str(row.get("ask_id") or "")
    ref = ask_ref(session_id, ask_id)
    mark = marks.get(ref) or {}
    read = mark.get("read_at") is not None
    created = int(row.get("created_at") or 0)
    questions = [q for q in (row.get("questions") or ()) if isinstance(q, Mapping)]
    return {
        "id": ref,
        "source": "ask",
        "priority": ASK_PRIORITY,
        "title": excerpt(first_question(row), 120),
        "excerpt": excerpt(first_question(row)),
        "created_at": created,
        "updated_at": created,
        "seq": int(mark.get("seq") or 0),
        "revision": 1,
        "read": read,
        "read_via": "explicit" if read else None,
        "read_surface": None,
        "dismissed": False,
        "repeat_count": 1,
        "session": sessions.get(session_id),
        # THE ASK ROW'S OWN WORKSPACE DIRECTORY, carried through the shape
        # (R3-2). ``asks/store.py`` sets ``row["cwd"]``, and the normalizer used
        # to drop it — so a rendered row with no stored title fell back to the
        # bare session id and the TUI's directory-name fallback could never fire
        # on a real row. The detail route reads the same value from this key.
        "cwd": str(row.get("cwd") or ""),
        "projects": projects.get(session_id),
        "ask": {
            "ask_id": ask_id,
            "status": str(row.get("status") or "open"),
            "deadline_at": int(row.get("expires_at") or 0),
            "question_count": len(questions),
            "dismissible": _ask_dismissible(row),
            # FOLDED UPDATES (``asks/dedupe.py``): ``notify`` text that only
            # restated this ask, riding it instead of being a second item.
            # ON THIS ITEM the key is ALWAYS PRESENT, as a list (``[]`` when
            # none), so a renderer reads one shape; it is a NEW key on the
            # item, so an older client simply ignores it. Contrast the ask
            # RECORD and ``pending_row``, where it is ABSENT when empty so the
            # frozen ask wire stays byte-identical for every older ask.
            # ``context_dropped`` (always an int here) counts entries the
            # fold's cap left out.
            "context_dropped": int(row.get("context_dropped") or 0),
            "context": [
                {
                    "title": str(entry.get("title") or ""),
                    "body_md": str(entry.get("body") or ""),
                    "at": int(entry.get("at") or 0),
                }
                for entry in (row.get("context") or ())
                if isinstance(entry, Mapping)
            ],
        },
        # The reel never dismisses an open ask (§2.3); it offers Answer.
        "actions": {"dismiss": False, "answer": True, "read": True},
        # Same contract as ``notify_item``. Set on a provably deleted
        # conversation's ask, which ``open_asks`` keeps listing until it is
        # settled or swept (round 1, Q-U1): its Dismiss/Decline settle locally
        # on the answers route, and a plain answer is refused
        # ``conversation_deleted``.
        **({"conversation_deleted": True} if sessions.deleted(session_id) else {}),
    }


def folded_context_md(item: Mapping[str, Any]) -> str:
    """An ask item's folded update text as one markdown body, or ``""``.

    The ONE place an ask's ``context`` list becomes prose, so the detail route,
    the relay and the TUI cannot render it three ways.
    """
    blocks: list[str] = []
    for entry in (item.get("ask") or {}).get("context") or ():
        if not isinstance(entry, Mapping):
            continue
        title = str(entry.get("title") or "").strip()
        body = str(entry.get("body_md") or "").strip()
        block = "\n\n".join(part for part in (f"**{title}**" if title else "", body) if part)
        if block:
            blocks.append(block)
    # No "+N earlier" marker here: it would be untranslated product copy inside
    # agent prose. The count rides ``ask.context_dropped`` for any surface to
    # localize; the TUI shows it in its catalogued section header.
    return "\n\n".join(blocks)


def waiting_items(
    config_dir: Path | str,
    store: NotificationStore,
    sessions: SessionFacts,
    projects: ProjectFacts,
    *,
    session_id: str | None = None,
    lapsed_visible_ms: int | None = None,
    asks: Sequence[Mapping[str, Any]] | None = None,
    marks: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Every open ask as an item, newest first (not paged: §2.1).

    ``asks``: the request's own :func:`open_asks` read, when the caller already
    has it — the index read costs ~100 ms on a real ask queue, and one list
    request used to pay it twice.
    """
    rows = list(
        asks if asks is not None else open_asks(config_dir, lapsed_visible_ms=lapsed_visible_ms)
    )
    if session_id:
        rows = [row for row in rows if str(row.get("session_id") or "") == session_id]
    if marks is None:
        refs = [ask_ref(str(r.get("session_id") or ""), str(r.get("ask_id") or "")) for r in rows]
        marks = store.ref_states(refs)
    return [ask_item(row, marks, sessions, projects) for row in rows]


def _waiting_counts_with_marks(
    rows: Sequence[Mapping[str, Any]], store: NotificationStore
) -> tuple[int, int, dict[str, dict[str, Any]]]:
    refs = [ask_ref(str(r.get("session_id") or ""), str(r.get("ask_id") or "")) for r in rows]
    marks = store.ref_states(refs)
    unread = sum(1 for ref in refs if (marks.get(ref) or {}).get("read_at") is None)
    return len(refs), unread, marks


def _waiting_counts(rows: Sequence[Mapping[str, Any]], store: NotificationStore) -> tuple[int, int]:
    total, unread, _marks = _waiting_counts_with_marks(rows, store)
    return total, unread


def unread_waiting_count(config_dir: Path | str, store: NotificationStore) -> int:
    return _waiting_counts(open_asks(config_dir), store)[1]


def session_attention_with_urgent(
    config_dir: Path | str, asks: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Sidebar facts for the whole fleet, including high-priority notice timestamps.

    Only open questions compete for position. A notification's read mark and
    the completion receipt are independent: neither settles the question.
    """
    from local_operator.asks import store as ask_store

    counts_by_id: dict[str, int] = {}
    opened: dict[str, int] = {}
    for row in asks:
        # Match conversation_only on live/cold projections. Native requests
        # still belong to the inbox, but have no answer card in this session.
        if ask_store.is_lapsed(row.get("status")) or ask_store.is_native_bridge_request(row):
            continue
        sid = str(row.get("session_id") or "")
        counts_by_id[sid] = counts_by_id.get(sid, 0) + 1
        at = int(row.get("created_at") or 0)
        if at > opened.get(sid, 0):
            opened[sid] = at
    _, notified, urgent = NotificationStore(config_dir).session_attention_facts()
    return counts_by_id, opened, notified, urgent


def session_attention(
    config_dir: Path | str, asks: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Backwards-compatible 3-tuple view of :func:`session_attention_with_urgent`."""
    counts_by_id, opened, notified, _urgent = session_attention_with_urgent(config_dir, asks)
    return counts_by_id, opened, notified


def counts(
    config_dir: Path | str,
    store: NotificationStore | None = None,
    *,
    asks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, int]:
    """Total pending asks and their unread subset have different meanings.

    The group keeps every pending ask; the badge sums unread_count and
    waiting_unread_count. Reading an ask never settles it. ``asks`` reuses a
    caller's own :func:`open_asks` read (same default window) instead of a
    second index read in the same request.
    """
    store = store or NotificationStore(config_dir)
    rows = list(asks) if asks is not None else open_asks(config_dir)
    refs = [ask_ref(str(r.get("session_id") or ""), str(r.get("ask_id") or "")) for r in rows]
    if isinstance(store, NotificationStore):
        unread, low_unread, high_water, marks = store.counts_with_low_and_ref_states(refs)
    else:
        combined_with_low: Any = getattr(store, "counts_with_low_and_ref_states", None)
        combined: Any = getattr(store, "counts_and_ref_states", None)
        if callable(combined_with_low):
            unread, low_unread, high_water, marks = combined_with_low(refs)
        elif callable(combined):
            unread, high_water, marks = combined(refs)
            low_unread = 0
        else:
            unread, high_water = store.counts()
            low_unread = 0
            marks = store.ref_states(refs)
    waiting = len(refs)
    waiting_unread = sum(1 for ref in refs if (marks.get(ref) or {}).get("read_at") is None)
    return {
        "unread_count": unread,
        "low_unread_count": low_unread,
        "waiting_count": waiting,
        "waiting_unread_count": waiting_unread,
        "high_water": high_water,
    }


def cursor_in_range(value: str | None) -> str | None:
    """Refuse a cursor whose stamp cannot be an epoch stamp (QA round 2).

    Length was bounded and magnitude was not, so ``9`` x 79 digits passed the
    wire and died in sqlite. The rule is the store's own: a stamp is a
    non-negative integer inside int64 (``store.CURSOR_STAMP_MAX``). A
    NON-NUMERIC cursor is the documented "from the top" case and stays
    accepted; only a well-formed stamp that cannot exist is refused.
    """
    from local_operator.notifications.store import CURSOR_STAMP_MAX

    if not value:
        return value
    stamp, _, _ = str(value).partition(".")
    try:
        magnitude = int(stamp)
    except ValueError:
        return value
    if not 0 <= magnitude <= CURSOR_STAMP_MAX:
        raise ValueError("cursor stamp is out of range")
    return value


def list_page(
    config_dir: Path | str,
    *,
    state: str = "unread",
    source: str | None = None,
    priority: str | None = None,
    session_id: str | None = None,
    cursor: str | None = None,
    limit: int = LIST_LIMIT_DEFAULT,
    lapsed_visible_ms: int | None = None,
    through_seq: int | None = None,
    include_session_counts: bool = False,
) -> dict[str, Any]:
    """``GET /v1/desktop/notifications`` (§5.2), as a plain dict.

    ``include_session_counts`` adds ``session_counts`` (see
    :meth:`NotificationStore.session_counts`), taken under this answer's own
    ``high_water`` so it describes the same snapshot as the page.
    """
    store = NotificationStore(config_dir)
    sessions = SessionFacts(config_dir)
    projects = ProjectFacts(config_dir)
    limit = max(1, min(int(limit), LIST_LIMIT_MAX))
    items: list[dict[str, Any]] = []
    next_cursor = None
    # Capture BEFORE rows: concurrent changes must never enlarge what this
    # response authorizes. The explicit observed set also bounds filters/pages.
    unread, low_unread, high_water = store.counts_with_low()
    if through_seq is not None:
        high_water = min(high_water, through_seq)
    if source in (None, "", "notify"):
        rows, next_cursor = store.list_items(
            state=state,
            priority=priority,
            session_id=session_id,
            cursor=cursor,
            limit=limit,
            through_seq=high_water,
        )
        items = [notify_item(row, sessions, projects) for row in rows]
    # ONE open-asks read per request: the badge figures and the waiting group
    # below are both derived from it (it used to be read twice per page one).
    asks = open_asks(config_dir, lapsed_visible_ms=lapsed_visible_ms)
    waiting_count, waiting_unread, ask_marks = _waiting_counts_with_marks(asks, store)
    answer: dict[str, Any] = {
        "items": items,
        "next_cursor": next_cursor,
        "unread_count": unread,
        "low_unread_count": low_unread,
        # Counted from the UNFILTERED open set, so a filter on this page never
        # shrinks the badge figure the same answer carries.
        "waiting_count": waiting_count,
        "waiting_unread_count": waiting_unread,
        "high_water": high_water,
    }
    if include_session_counts:
        (
            answer["session_counts"],
            answer["agent_unread_at_ms"],
            answer["agent_urgent_at_ms"],
        ) = store.session_attention_facts(through_seq=high_water)
    # ``waiting`` rides the FIRST page only (no cursor): asks are not paged, so
    # a second page repeating them would double-render the pinned group. Not
    # under ``state=dismissed`` (an open ask cannot be dismissed through the
    # reel) nor ``source=notify``; a priority filter below high excludes them,
    # because an open ask always reports high.
    if not cursor and source in (None, "", "ask") and state != "dismissed":
        waiting = waiting_items(
            config_dir,
            store,
            sessions,
            projects,
            session_id=session_id,
            lapsed_visible_ms=lapsed_visible_ms,
            asks=asks,
            marks=ask_marks,
        )
        if priority and priority != ASK_PRIORITY:
            waiting = []
        # Pending is not unread: even on the unread-updates tab the waiting
        # group keeps every live ask. Reading changes its badge/row treatment,
        # never the fact that an agent is waiting for the operator.
        answer["waiting"] = waiting
    answer["observed"] = [
        {"id": item["id"], "revision": item["revision"]}
        for item in items + answer.get("waiting", [])
    ]
    return answer


def detail(
    config_dir: Path | str,
    item_id: str,
    *,
    lapsed_visible_ms: int | None = None,
    anchor_excerpt: Any = None,
) -> dict[str, Any] | None:
    """``GET /v1/desktop/notifications/{id}`` (§5.2), or ``None`` when unknown.

    ``anchor_excerpt`` is a callable ``(session_dir, anchor_id) -> str`` the
    route supplies (it reads the transcript); absent or failing means
    ``anchor: null`` — honest absence rather than a guessed line.
    """
    from local_operator.asks import store as ask_store
    from local_operator.notification_claims import mirrored_team_restore_issuer

    store = NotificationStore(config_dir)
    sessions = SessionFacts(config_dir)
    projects = ProjectFacts(config_dir)
    kwargs: dict[str, Any] = {}
    if lapsed_visible_ms is not None:
        kwargs["lapsed_visible_ms"] = lapsed_visible_ms
    parsed = parse_ask_ref(item_id)
    if parsed is not None:
        session_id, ask_id = parsed
        rows = [
            row
            for row in ask_store.session_asks(config_dir, session_id, **kwargs)
            if str(row.get("ask_id") or "") == ask_id
            and ask_store.is_outstanding(row.get("status"))
        ]
        if not rows:
            return None
        marks = store.ref_states([item_id])
        item = ask_item(rows[0], marks, sessions, projects)
        folded = folded_context_md(item)
        if folded:
            # Folded update text (``asks/dedupe.py``) as the ask's body, the key
            # every detail renderer already draws for an update — so the phone
            # and desktop show it with the question without a client change.
            # Absent when nothing was folded: the ask detail keeps its old shape.
            item["body_md"] = folded
        history: list[dict[str, Any]] = []
        anchor = None
    else:
        row = store.get(item_id)
        if row is None:
            return None
        session_id = str(row.get("session_id") or "")
        issuer = mirrored_team_restore_issuer(row.get("key"), session_id)
        item = notify_item(row, sessions, projects, receipt_only=issuer is not None)
        history = store.history(item_id)
        if issuer is not None:
            from local_operator.notifications.team_restore import (
                TeamRestoreOpen,
                check_team_restore_open,
            )

            # Detail is a local receipt, not a request for the conversation's
            # anchor, asks or workspace. A same-ID local folder may be unrelated.
            item["body_md"] = str(row.get("body_md") or "")
            checked = check_team_restore_open(Path(config_dir), session_id, issuer)
            available = isinstance(checked, TeamRestoreOpen)
            item["receipt_open_available"] = available  # Existing TUI/relay contract.
            item["receipt_open_status"] = (
                "available"
                if available
                else "denied" if checked == "remote_forbidden" else "unverified"
            )
            return {
                "item": item,
                "history": history,
                "session": item["session"],
                "anchor": None,
                "projects": [],
                "asks": [],
            }
        anchor = None
        anchor_id = str(row.get("anchor_id") or "")
        if anchor_id and callable(anchor_excerpt):
            try:
                text = anchor_excerpt(Path(config_dir) / "sessions" / session_id, anchor_id)
            except Exception:  # noqa: BLE001 — honest absence
                text = ""
            if text:
                anchor = {"id": anchor_id, "excerpt": str(text)[:600]}
        item["body_md"] = str(row.get("body_md") or "")
        item["links"] = list(row.get("links") or [])
    return {
        "item": item,
        "history": history,
        "session": {**item["session"], "cwd": _session_cwd(config_dir, session_id)},
        "anchor": anchor,
        "projects": item["projects"],
        "asks": ask_store.session_asks(config_dir, session_id, **kwargs),
    }


def _session_cwd(config_dir: Path | str, session_id: str) -> str:
    try:
        from local_operator.asks import store as ask_store

        entry = ask_store.read_entry(config_dir, session_id)
        if entry and entry.get("cwd"):
            return str(entry["cwd"])
    except Exception:  # noqa: BLE001
        pass
    return ""


def apply_patch(
    config_dir: Path | str,
    op: str,
    *,
    ids: Sequence[Mapping[str, Any]] | None = None,
    session_id: str | None = None,
    through_seq: int | None = None,
    all_items: bool = False,
    observed: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply only explicitly observed revisions, across both source stores.

    Bulk targets echo the list's ``observed`` tokens. A scalar SQLite watermark
    cannot identify an ask (which lives in another store), nor encode a page or
    filter. Never repair missing tokens by discovering the current ask set:
    that would silently include a new, unseen ask. ``session_id`` only narrows.
    """
    store = NotificationStore(config_dir)
    changed: list[str] = []
    skipped: list[dict[str, str]] = []
    notify_ids: list[tuple[str, int]] | None = None
    asks: list[dict[str, Any]] | None = None
    bulk = ids is None
    if bulk:
        if observed is None or through_seq is None:
            raise ValueError("bulk writes require observed tokens and through_seq")
        # ONE READ FOR THE WHOLE BATCH (CD6): the per-token ``store.get`` this
        # replaces opened a connection per observed entry, up to 500 of them.
        owners = store.session_ids(
            [
                str(entry.get("id") or "")
                for entry in observed
                if not str(entry.get("id") or "").startswith(ASK_REF_PREFIX)
            ]
        )
        bounded = []
        for entry in observed:
            item_id = str(entry.get("id") or "")
            if item_id.startswith(ASK_REF_PREFIX):
                belongs = item_id.split(":", 2)[1]
            else:
                belongs = owners.get(item_id, "")
            if all_items or belongs == session_id:
                bounded.append(entry)
        ids = bounded
    if ids is not None:
        notify_ids = []
        ask_refs: list[str] = []
        # Read once and reused by the badge below: the reel never writes the
        # ask log, so this patch cannot change the open set it read.
        asks = open_asks(config_dir)
        open_refs = {
            ask_ref(str(r.get("session_id") or ""), str(r.get("ask_id") or "")) for r in asks
        }
        for entry in ids:
            item_id = str(entry.get("id") or "")
            if item_id.startswith(ASK_REF_PREFIX):
                if op in ("dismiss", "undismiss"):
                    skipped.append({"id": item_id, "reason": "live_ask"})
                elif item_id not in open_refs:
                    skipped.append({"id": item_id, "reason": "unknown"})
                elif int(entry.get("revision") or 0) != 1:
                    skipped.append({"id": item_id, "reason": "stale_revision"})
                else:
                    ask_refs.append(item_id)
            else:
                notify_ids.append((item_id, int(entry.get("revision") or 0)))
        if ask_refs:
            moved = store.mark_refs(ask_refs, read=op == "read")
            changed.extend(moved)
            skipped.extend(
                {"id": ref, "reason": "already"} for ref in ask_refs if ref not in set(moved)
            )
    if notify_ids:
        result = store.apply(
            op,
            ids=notify_ids,
            through_seq=through_seq if bulk else None,
        )
        changed.extend(result.changed)
        skipped.extend(result.skipped)
    badge = counts(config_dir, store, asks=asks)
    return {
        **badge,
        "changed": changed,
        "skipped": skipped,
    }


def apply_seen(
    config_dir: Path | str,
    items: Iterable[Mapping[str, Any]],
    evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """``POST /v1/desktop/notifications/seen`` (§6.4): per item, evidence re-checked."""
    store = NotificationStore(config_dir)
    result = store.seen(
        list(items),
        session_id=str(evidence.get("session_id") or ""),
        input_at_ms=int(evidence.get("input_at_ms") or 0),
        visible_since_ms=int(evidence.get("visible_since_ms") or 0),
        surface=str(evidence.get("surface") or ""),
    )
    badge = counts(config_dir, store)
    return {
        **badge,
        "changed": result.changed,
        "skipped": result.skipped,
    }
