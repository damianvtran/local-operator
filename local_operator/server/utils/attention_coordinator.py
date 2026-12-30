"""Pool-level shared attention poller replacing per-bridge 1 Hz SQLite loops.

WHY THIS EXISTS. Previously every resident ``DesktopSessionBridge`` (up to 64)
ran its own independent 1 Hz ``asyncio.to_thread(store.revision)`` loop,
producing up to 64 SQLite opens/sec on Python's default thread pool — each
capable of holding a worker thread for up to 10.8 s on ``SQLITE_BUSY``.

ONE COORDINATOR PER ``DesktopSessions`` POOL replaces all local bridge loops
with a single 1 Hz tick on ``executors.background``:

1. Three ``os.stat`` calls (``attention.db``, ``-wal``, ``-journal``) via
   :func:`_db_fingerprint`. On a quiet store between periodic authoritative
   checks this performs **zero** SQLite calls.
2. When the DB fingerprint moved, a previous poll failed, a newly registered
   session needs its baseline, or the periodic authoritative recovery interval
   elapsed, calls **one** ``store.revision()``.
3. Only when the revision moved (or the DB inode was replaced / recovered from
   error) calls **one** batched ``store.state_many(...)`` for all registered
   local sessions and wakes only the subscribers whose state changed (or who
   need an initial/recovery commit) via their per-subscriber ``asyncio.Event``.

Each local bridge keeps a lightweight, zero-I/O ``bridge.attention_task`` that
awaits its subscriber ``asyncio.Event`` so existing ``bridge.attention_task``
and ``bridge.attention_poll_key`` lifecycle contracts remain intact while
dropping steady-state SQLite polling from O(bridges) to O(1).
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_operator.server.utils.executors import run_background
from local_operator.session.attention import AttentionStore

logger = logging.getLogger(__name__)

#: Steady-state tick cadence for the shared coordinator.
POLL_INTERVAL_S = 1.0

#: Bounded periodic authoritative ``store.revision()`` interval.
#:
#: A stat fingerprint is an optimization rather than proof (coarse filesystem
#: timestamps or same-granule sidecar updates can hide a write), so one
#: authoritative ``revision()`` read still runs periodically across the whole
#: pool — 1 read every 3 s for up to 64 bridges (0.33/s vs 64/s before) while
#: keeping quiet intermediate ticks completely SQLite-free.
AUTHORITATIVE_INTERVAL_S = 3.0


def _stat_fingerprint(path: Path) -> tuple[int, int, int] | None:
    """``(st_ino, st_size, st_mtime_ns)`` for ``path``, or ``None`` if absent."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _db_fingerprint(path: Path) -> tuple[tuple[int, int, int] | None, ...]:
    """Three-stat doorbell covering a SQLite DB and its WAL/journal sidecars."""
    return (
        _stat_fingerprint(path),
        _stat_fingerprint(Path(f"{path}-wal")),
        _stat_fingerprint(Path(f"{path}-journal")),
    )


@dataclass
class AttentionSubscription:
    """Per-bridge handle registered with :class:`AttentionCoordinator`."""

    id: str
    session_id: str
    event: asyncio.Event = field(default_factory=asyncio.Event)
    revision: tuple[int, int, int] | None = None
    state: dict[str, Any] | None = None
    error: BaseException | None = None
    has_update: bool = False


class AttentionCoordinator:
    """Single shared 1 Hz attention poller for all local bridges in a pool."""

    def __init__(
        self,
        store: AttentionStore,
        *,
        executors: Any = None,
        poll_interval_s: float = POLL_INTERVAL_S,
        authoritative_interval_s: float = AUTHORITATIVE_INTERVAL_S,
    ) -> None:
        self.store = store
        self._executors = executors
        self._poll_interval_s = poll_interval_s
        self._authoritative_interval_s = authoritative_interval_s
        self._subscribers: dict[str, AttentionSubscription] = {}
        self._pending_initial: set[str] = set()
        self._last_states: dict[str, dict[str, Any]] = {}
        self._fingerprint: tuple[tuple[int, int, int] | None, ...] | None = None
        self._revision: tuple[int, int, int] | None = None
        self._last_authoritative_at: float = 0.0
        self._last_failed: bool = False
        #: Monotonic time of the last successful tick -- quiet, unchanged,
        #: changed or initial all affirm the state ``_last_states`` holds for
        #: every subscribed session. Read by ``confirmed_at`` for a bridge
        #: whose held attention state equals that entry.
        self._confirmed_at: float = 0.0
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    @property
    def subscriber_count(self) -> int:
        """Number of currently registered local bridge subscribers."""
        return len(self._subscribers)

    @property
    def running(self) -> bool:
        """Whether the shared background poller task is currently live."""
        return self._task is not None and not self._task.done()

    def confirmed_at(self, session_id: str, state: dict[str, Any]) -> float:
        """Monotonic time the coordinator last confirmed ``state`` for ``session_id``.

        WHAT THIS IS FOR. A bridge holds an attention state it got from a push
        or its own read. On every successful tick the coordinator confirms
        EVERY subscribed session's state: a quiet tick (the DB fingerprint did
        not move) and an unchanged revision read confirm the last read still
        stands, and a changed tick's ``state_many`` reads all subscribed
        identities in one snapshot. So a write to some OTHER conversation moves
        the revision without un-confirming this session -- the held state is
        still the store's answer, and this returns the time the last tick
        confirmed it (``_confirmed_at``).

        ``0.0`` (never confirmed, unsubscribed, or the coordinator holds a
        DIFFERENT state for the session) leaves the caller on its own read
        path.
        """
        held = self._last_states.get(session_id)
        if held is None or held != state:
            return 0.0
        return self._confirmed_at

    def register(self, session_id: str, *, auto_start: bool = True) -> AttentionSubscription:
        """Subscribe ``session_id`` and lazily start the shared poller."""
        sub = AttentionSubscription(id=secrets.token_hex(8), session_id=session_id)
        self._subscribers[sub.id] = sub
        self._pending_initial.add(sub.id)
        if auto_start:
            self._ensure_started()
        return sub

    def unregister(self, sub: AttentionSubscription) -> None:
        """Drop ``sub`` and stop the shared poller when no subscribers remain."""
        self._subscribers.pop(sub.id, None)
        self._pending_initial.discard(sub.id)
        if not any(other.session_id == sub.session_id for other in self._subscribers.values()):
            self._last_states.pop(sub.session_id, None)
        if not self._subscribers:
            task = self._task
            self._task = None
            self._loop = None
            self._wake = None
            self._fingerprint = None
            self._revision = None
            self._last_authoritative_at = 0.0
            self._last_failed = False
            self._confirmed_at = 0.0
            self._last_states.clear()
            if task is not None and not task.done():
                task.cancel()

    def _ensure_started(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._task is not None and not self._task.done() and self._loop is loop:
            if self._wake is not None:
                self._wake.set()
            return
        self._loop = loop
        self._wake = asyncio.Event()
        self._task = loop.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        current = asyncio.current_task()
        try:
            while self._subscribers:
                await self.tick()
                if not self._subscribers:
                    return
                wake = self._wake
                if wake is None:
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                wake.clear()
                # If a brand-new subscriber registered while ``tick()`` was
                # awaiting the worker thread, run the next cycle immediately so
                # the new bridge does not wait a full poll interval for its baseline.
                if self._pending_initial:
                    continue
                try:
                    await asyncio.wait_for(wake.wait(), timeout=self._poll_interval_s)
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        finally:
            if self._task is current:
                self._task = None
                self._loop = None
                self._wake = None

    def _poll_once(
        self,
        identities: list[str],
        missing_identities: list[str],
        check_authoritative: bool,
        force_read: bool,
        prev_fingerprint: tuple[tuple[int, int, int] | None, ...] | None,
        prev_revision: tuple[int, int, int] | None,
    ) -> tuple[
        str,
        tuple[tuple[int, int, int] | None, ...],
        tuple[int, int, int] | None,
        dict[str, dict[str, Any]] | None,
    ]:
        """Single background-thread poll step: 3 stats, optional 1 revision + 1 batch read."""
        fingerprint = _db_fingerprint(self.store.path)
        prev_main_ino = (
            prev_fingerprint[0][0]
            if prev_fingerprint is not None and prev_fingerprint[0] is not None
            else None
        )
        curr_main_ino = fingerprint[0][0] if fingerprint[0] is not None else None
        db_replaced = prev_fingerprint is not None and curr_main_ino != prev_main_ino
        fingerprint_moved = prev_fingerprint is None or fingerprint != prev_fingerprint
        need_revision = (
            force_read or fingerprint_moved or check_authoritative or bool(missing_identities)
        )
        if not need_revision:
            return ("quiet", fingerprint, prev_revision, None)
        revision = self.store.revision()
        revision_moved = (
            prev_revision is None or revision != prev_revision or force_read or db_replaced
        )
        if revision_moved:
            fetched = self.store.state_many(identities) if identities else {}
            if fingerprint[1] is None:
                # Opening a WAL-mode DB read-only can materialize a 0-byte -wal
                # sidecar. Adopt it only when main/journal are unchanged and the
                # WAL is strictly empty (0 bytes -> 0 frames) so a concurrent
                # writer can never be masked while avoiding a spurious extra tick.
                post = _db_fingerprint(self.store.path)
                if (
                    post[0] == fingerprint[0]
                    and post[2] == fingerprint[2]
                    and post[1] is not None
                    and post[1][1] == 0
                ):
                    fingerprint = post
            return ("changed", fingerprint, revision, fetched)
        if missing_identities:
            fetched = self.store.state_many(missing_identities)
            return ("initial", fingerprint, revision, fetched)
        return ("unchanged", fingerprint, revision, None)

    async def tick(self) -> bool:
        """Run one coordinated poll step; returns True when states were fetched."""
        subs = list(self._subscribers.values())
        if not subs:
            return False
        initial_ids = set(self._pending_initial)
        session_ids = list(dict.fromkeys(sub.session_id for sub in subs))
        identities = [f"session/{sid}" for sid in session_ids]
        missing_identities = [
            f"session/{sid}" for sid in session_ids if sid not in self._last_states
        ]
        now = time.monotonic()
        was_failed = self._last_failed
        check_authoritative = (
            self._fingerprint is None
            or (now - self._last_authoritative_at) >= self._authoritative_interval_s
        )
        try:
            outcome, fingerprint, revision, fetched = await run_background(
                self._executors,
                self._poll_once,
                identities,
                missing_identities,
                check_authoritative,
                was_failed,
                self._fingerprint,
                self._revision,
            )
        except Exception as error:  # noqa: BLE001 — transient store error costs one tick
            if not self._subscribers:
                return False
            self._last_failed = True
            self._fingerprint = None
            # A failed tick confirmed nothing: the bridge's own round must run.
            self._confirmed_at = 0.0
            for sub in list(self._subscribers.values()):
                sub.error = error
                sub.has_update = True
                sub.event.set()
            return False

        if not self._subscribers:
            return False

        # This tick checked the store (its fingerprint, its revision, or both
        # and the states): every subscribed session's held state is the store's
        # answer as of now, which is the confirmation ``confirmed_at`` hands to
        # a bridge holding that state.
        self._confirmed_at = time.monotonic()

        if outcome == "quiet":
            # A subscriber that registered for a session already present in
            # ``_last_states`` while the DB stayed quiet still receives its
            # cached baseline without paying any SQLite query.
            if initial_ids and self._revision is not None:
                for sub_id in initial_ids:
                    sub = self._subscribers.get(sub_id)
                    if sub is None:
                        continue
                    cached = self._last_states.get(sub.session_id)
                    if cached is not None:
                        sub.revision = self._revision
                        sub.state = copy.deepcopy(cached)
                        sub.error = None
                        sub.has_update = True
                        sub.event.set()
                        self._pending_initial.discard(sub.id)
            return False

        self._last_failed = False
        self._fingerprint = fingerprint
        self._revision = revision
        self._last_authoritative_at = time.monotonic()

        active_sids = {sub.session_id for sub in self._subscribers.values()}
        for sub in list(self._subscribers.values()):
            sid = sub.session_id
            identity = f"session/{sid}"
            if fetched is not None and identity in fetched:
                has_fetched = True
                new_state: dict[str, Any] | None = fetched[identity]
            else:
                has_fetched = False
                new_state = self._last_states.get(sid)
            state_changed = has_fetched and new_state != self._last_states.get(sid)
            needs_notify = (
                state_changed or sub.id in initial_ids or was_failed or sub.error is not None
            )
            if needs_notify and new_state is not None:
                sub.revision = revision
                sub.state = copy.deepcopy(new_state)
                sub.error = None
                sub.has_update = True
                sub.event.set()
                self._pending_initial.discard(sub.id)

        if fetched is not None:
            for identity, state in fetched.items():
                sid = identity.split("/", 1)[1] if "/" in identity else identity
                if sid in active_sids:
                    self._last_states[sid] = state
        for stale_sid in list(self._last_states):
            if stale_sid not in active_sids:
                self._last_states.pop(stale_sid, None)

        return outcome in {"changed", "initial"}

    async def close(self) -> None:
        """Stop the shared poller and clear all subscriptions cleanly. Idempotent."""
        task = self._task
        self._task = None
        self._loop = None
        self._wake = None
        self._subscribers.clear()
        self._pending_initial.clear()
        self._last_states.clear()
        self._fingerprint = None
        self._revision = None
        self._last_authoritative_at = 0.0
        self._last_failed = False
        self._confirmed_at = 0.0
        if task is not None:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
