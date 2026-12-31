"""Publish one backend's desktop delivery presence for every sibling process.

The writer half of :mod:`local_operator.session.runtime.presence`. The HTTP
server owns it because it is the only process that can see the desktop app's
live feed subscriptions — and, unlike the app itself, it is on the machine
whose runtimes need the answer. A paired app on another host therefore reports
through ``POST /v1/desktop/presence`` and the answer materialises here, where
``local_operator serve``'s session runtimes read it.

WHY IT AGGREGATES RATHER THAN FORWARDS. ``can_notify`` must mean "whoever holds
this can actually deliver", which is the same standard the per-session watch
lease is held to (``docs/DESKTOP_API.md``). So a claim is believed only while
its SSE socket is live — a dropped socket revokes it — and three consecutive
missed beats expire it. The aggregate is therefore never "an app once said
yes"; it is "an app said yes and is still answering".

THE DIRECTORY PERMISSIONS ARE THE AUTHORIZATION STORY, copied from
``viewers.publish_viewer`` rather than reinvented: 0700 directory, 0600 file,
staged write so a reader sees either the old file or the new one and never a
half-written one. A torn read here would be read as "no desktop app", which is
a silently wrong answer to a routing question rather than an error.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_operator.server.utils.executors import run_interactive
from local_operator.session.runtime.presence import (
    PRESENCE_BEAT_S,
    PRESENCE_TTL_S,
    DeskReport,
    delivery_dir,
    delivery_record_path,
    ensure_delivery_dir,
    materialise_desk_report,
)
from local_operator.session.runtime.registry import pid_alive

logger = logging.getLogger(__name__)

#: How long a SIBLING's record must have been silent before this publisher may
#: unlink it (review round 2, R15).
#:
#: TWO full TTLs, and the multiplier is the safety argument: the reader has
#: already stopped believing the record one TTL earlier, and the owner has missed
#: six beats — so nothing is being taken away from a publisher that is merely
#: slow, and a process that resumes beating simply rewrites its record through
#: the staged ``os.replace`` below. One TTL would be the shortest thing that
#: works and would race a sibling whose beat was delayed by a busy loop.
DEAD_RECORD_AGE_S = 2 * PRESENCE_TTL_S
#: Minimum interval between sibling dead-record sweeps after the initial beat.
#: The first beat always prunes (``_last_pruned_at == 0.0``), while steady-state
#: 15 s heartbeats skip redundant ``glob`` + per-file reads.
PRUNE_INTERVAL_S = 120.0


@dataclass
class PresenceClaim:
    """One live feed subscription's assertion about its app.

    Refreshed wholesale by every beat: a client that stops sending the window
    state is not "still focused", it is unknown, and the last known value is
    deliberately NOT retained — an app that crashed with its window focused
    would otherwise keep suppressing a runtime banner from beyond its own
    heartbeat.
    """

    can_notify: bool = False
    #: The notification kinds this app claims it can deliver. Empty means "no
    #: claim", which the reader treats as "reaches nothing" rather than "any
    #: kind": an app that forgot to advertise must not win rung 2 for a kind
    #: nobody checked. See ``session/runtime/presence``.
    kinds: frozenset[str] = frozenset()
    #: Whether the app currently has a window at all. A windowless app (macOS
    #: dock, no window) can raise a banner — Electron's Notification is
    #: window-independent — but cannot be DISPLAYING anything, so the reader
    #: discards its ``session_id``.
    has_window: bool = False
    session_id: str = ""
    focused: bool = False
    visible: bool = False
    minimized: bool = False
    seen_at: float = field(default_factory=time.monotonic)
    #: ADR 0008: the desk report this beat carried, materialised on THIS
    #: server's wall clock at receipt, or ``None`` for a beat with no desk
    #: fields. Refreshed wholesale like every other field: a later beat that
    #: omits them drops the report rather than keeping a deadline alive.
    #: Deliberately NOT ``seen_at``'s monotonic domain — the push daemon reads
    #: it from another process (see ``presence.DeskReport``).
    desk: DeskReport | None = None


class DesktopDeliveryPublisher:
    """The lease ONE HTTP server owns, published in its own record (R6).

    Created with the feed and torn down with it. Every method is safe to call
    from the event loop: the only filesystem work is the small staged write
    below, which is the same cost ``viewer_server.note_session`` already pays
    on the TUI's focus path.

    WHAT THIS CLASS MAY WITHDRAW. Only its own record, named by
    :attr:`instance_id`. Several serve processes can be live on one machine at
    once — that is ordinary here, since each config root gets its own — and
    while they shared a single ``run/desktop/delivery.json`` the last writer
    decided the whole machine's answer and the first process to exit deleted a
    live sibling's lease. Ownership is the fix, and it is why ``close`` unlinks a
    path derived from this instance rather than the machine-wide one.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        #: The serve instance this lease belongs to. Not a credential and not a
        #: routing token — diagnostics, so an operator looking at a stale file
        #: can tell which server wrote it.
        self.instance_id = uuid.uuid4().hex
        self.claims: dict[str, PresenceClaim] = {}
        self._beat_task: asyncio.Task[None] | None = None
        #: Protects strictly in-memory state (``claims``, ``_write_gen``,
        #: ``_closed``, ``_last_pruned_at``, ``_beat_task``). NEVER held across
        #: any disk syscall so loop readers/mutators never stall on filesystem I/O.
        self._lock = threading.Lock()
        #: Serialises filesystem mutations (``os.replace``, ``unlink``,
        #: ``ensure_delivery_dir``, ``_prune_dead_records``). Lock order:
        #: ``_io_lock`` may wrap brief ``_lock`` snapshots; ``_lock`` must never
        #: be held while acquiring ``_io_lock``.
        self._io_lock = threading.Lock()
        self._write_gen = 0
        self._closed = False
        self._last_pruned_at = 0.0

    # -- the route's two entry points --------------------------------------

    @staticmethod
    def _build_claim(
        *,
        can_notify: bool,
        can_notify_kinds: list[str] | None = None,
        session_id: str = "",
        window: dict[str, Any] | None = None,
        idle_s: int | None = None,
        locked: bool | None = None,
        idle_trusted: bool | None = None,
        away_after_s: int | None = None,
    ) -> PresenceClaim:
        state = window if isinstance(window, dict) else {}
        raw_kinds = can_notify_kinds if isinstance(can_notify_kinds, list) else []
        desk = None
        if any(value is not None for value in (idle_s, locked, idle_trusted, away_after_s)):
            desk = materialise_desk_report(
                received_at=time.time(),
                idle_s=idle_s,
                locked=locked,
                idle_trusted=idle_trusted,
                away_after_s=away_after_s,
            )
        return PresenceClaim(
            desk=desk,
            can_notify=bool(can_notify),
            kinds=frozenset(str(kind) for kind in raw_kinds if isinstance(kind, str)),
            has_window=bool(state.get("exists")),
            session_id=str(session_id or ""),
            focused=bool(state.get("focused")),
            visible=bool(state.get("visible")),
            minimized=bool(state.get("minimized")),
        )

    def update(
        self,
        subscription_id: str,
        *,
        can_notify: bool,
        can_notify_kinds: list[str] | None = None,
        session_id: str = "",
        window: dict[str, Any] | None = None,
        idle_s: int | None = None,
        locked: bool | None = None,
        idle_trusted: bool | None = None,
        away_after_s: int | None = None,
    ) -> None:
        """Record one subscription's beat and republish the aggregate.

        The four desk fields (ADR 0008) are optional. When ANY is present the
        claim gets a :class:`DeskReport` stamped with ``time.time()`` here, at
        receipt; when none is, the claim has no report and the published record
        carries no ``desk`` key at all, i.e. exactly today's shape. The values
        are never logged (ADR 0008 §3.1 privacy).

        Called from synchronous callers and unit tests; async HTTP routes use
        :meth:`update_off_loop` so MainThread never blocks on disk I/O. Must
        not raise: a malformed window object degrades to "not attended" rather
        than failing the app's heartbeat.
        """
        claim = self._build_claim(
            can_notify=can_notify,
            can_notify_kinds=can_notify_kinds,
            session_id=session_id,
            window=window,
            idle_s=idle_s,
            locked=locked,
            idle_trusted=idle_trusted,
            away_after_s=away_after_s,
        )
        with self._lock:
            if self._closed:
                return
            self.claims[subscription_id] = claim
            self._write_gen += 1
            gen = self._write_gen
        self._write(expected_gen=gen)
        self._ensure_beat()

    async def update_off_loop(
        self,
        subscription_id: str,
        *,
        can_notify: bool,
        can_notify_kinds: list[str] | None = None,
        session_id: str = "",
        window: dict[str, Any] | None = None,
        idle_s: int | None = None,
        locked: bool | None = None,
        idle_trusted: bool | None = None,
        away_after_s: int | None = None,
        executors: Any = None,
    ) -> None:
        """Async variant of :meth:`update` that persists off the event loop.

        Mutates ``claims`` and bumps ``_write_gen`` synchronously under
        ``_lock``, arms the beat task on the loop, then offloads disk I/O
        (with ``prune=False`` so hot requests never sweep sibling records)
        while still awaiting persistence before the HTTP handler replies 200.
        """
        claim = self._build_claim(
            can_notify=can_notify,
            can_notify_kinds=can_notify_kinds,
            session_id=session_id,
            window=window,
            idle_s=idle_s,
            locked=locked,
            idle_trusted=idle_trusted,
            away_after_s=away_after_s,
        )
        with self._lock:
            if self._closed:
                return
            self.claims[subscription_id] = claim
            self._write_gen += 1
            gen = self._write_gen
        self._ensure_beat()
        if executors is not None:
            await run_interactive(executors, self._write, expected_gen=gen, prune=False)
        else:
            await asyncio.to_thread(self._write, expected_gen=gen, prune=False)

    def drop_claim_only(self, subscription_id: str) -> tuple[bool, int]:
        """Revoke one subscription's in-memory claim with zero disk I/O.

        Returns ``(changed, write_gen)`` so async disconnect paths can clear
        in-memory state synchronously before persisting ``_write(expected_gen=gen,
        prune=False)`` off-loop inside a shielded cancel scope. When the last
        live claim is removed, cancels the background beat task safely too.
        """
        beat_task: asyncio.Task[None] | None = None
        with self._lock:
            if self.claims.pop(subscription_id, None) is None:
                return False, self._write_gen
            if not self.claims:
                beat_task = self._beat_task
                self._beat_task = None
            if self._closed:
                changed = False
                gen = self._write_gen
            else:
                self._write_gen += 1
                gen = self._write_gen
                changed = True
        if beat_task is not None:
            self._cancel_task_threadsafe(beat_task)
        return changed, gen

    def drop(self, subscription_id: str) -> None:
        """Revoke one subscription's claim, on its socket's disconnect.

        THE LOAD-BEARING REVOCATION. Route 11 of the design's risk list is "rung
        2 staying eligible while the desktop's feed is actually dead": a lease
        withdrawn only on a missed heartbeat leaves a 45 s window in which the
        runtime stays silent for a banner nobody can raise. The SSE socket is
        the liveness signal, so its teardown takes the claim with it — the same
        rule ``DesktopSubscription.overflow`` applies to a session stream.
        """
        changed, gen = self.drop_claim_only(subscription_id)
        if changed:
            self._write(expected_gen=gen, prune=False)

    @staticmethod
    def _cancel_task_threadsafe(beat_task: asyncio.Task[None]) -> None:
        """Cancel ``beat_task`` on its owning event loop without cross-thread races."""
        beat_loop = beat_task.get_loop()
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is beat_loop:
            beat_task.cancel()
        else:
            # ``asyncio.Task.cancel()`` is not thread-safe: under debug mode it raises
            # ``RuntimeError`` and otherwise fails to wake a sleeping selector.
            with contextlib.suppress(RuntimeError):
                beat_loop.call_soon_threadsafe(beat_task.cancel)

    def cancel_beat(self) -> None:
        """Cancel the background heartbeat task safely from any thread."""
        with self._lock:
            beat_task = self._beat_task
            self._beat_task = None
        if beat_task is not None:
            self._cancel_task_threadsafe(beat_task)

    def close(self) -> None:
        """Stop beating and withdraw THIS instance's record. Idempotent, never raises.

        Withdrawing only its own record is the point (R6): this is an exit path,
        and it used to delete the machine-wide file — so a stopping server took a
        live sibling's lease with it. The sibling's own reader now keeps seeing
        the sibling.
        """
        with self._lock:
            self._closed = True
            beat_task = self._beat_task
            self._beat_task = None
            self._write_gen += 1
            self.claims.clear()
        if beat_task is not None:
            self._cancel_task_threadsafe(beat_task)
        with self._io_lock:
            try:
                self._record_path().unlink()
            except OSError:
                # Best-effort by contract, like ``unpublish_viewer``: an exit path
                # must not raise over a missing file.
                pass

    def _record_path(self) -> Path:
        """This instance's own record. The ONLY delivery path this class may remove."""
        return delivery_record_path(self.instance_id, self.root)

    def claims_snapshot(self) -> tuple[tuple[str, PresenceClaim], ...]:
        """Return a thread-safe snapshot of ``(subscription_id, claim)`` pairs."""
        with self._lock:
            return tuple(self.claims.items())

    def present(self) -> bool:
        """Whether the aggregate currently asserts reachability."""
        with self._lock:
            return any(claim.can_notify for claim in self.claims.values())

    def kinds(self) -> frozenset[str]:
        """Every kind any live claim says it can deliver.

        A union rather than an intersection: two subscribers are two windows,
        and a kind either of them can deliver IS deliverable by this app.
        """
        with self._lock:
            return frozenset(
                kind for claim in self.claims.values() if claim.can_notify for kind in claim.kinds
            )

    # -- the beat ----------------------------------------------------------

    def _ensure_beat(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._beat_task is not None and not self._beat_task.done():
                return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop (a synchronous caller, or a test driving the methods
            # directly). The write above already happened; only the renewals
            # need a loop, and there is nothing to renew them for.
            return
        with self._lock:
            if self._closed:
                return
            if self._beat_task is not None and not self._beat_task.done():
                return
            self._beat_task = loop.create_task(self._beat_loop())

    async def _beat_loop(self) -> None:
        """Renew the lease every beat, and expire what nobody is renewing.

        The writer's own ``heartbeat_at`` must never be freshened on behalf of a
        claim that has stopped arriving: that would be the server asserting "the
        app is still there" on evidence it does not have, and would keep rung 2
        eligible for a dead app indefinitely. So the beat first drops anything
        older than the TTL, then writes only if something survives.
        """
        try:
            while True:
                await asyncio.sleep(PRESENCE_BEAT_S)
                with self._lock:
                    if self._closed:
                        return
                    self._reap()
                    self._write_gen += 1
                    gen = self._write_gen
                    empty = not self.claims
                await asyncio.to_thread(self._write, expected_gen=gen, prune=True)
                if empty:
                    # Nothing left to assert. Stop ticking; the next claim
                    # restarts the loop.
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a lease is chrome; never break the server
            logger.debug("desktop delivery presence beat failed", exc_info=True)

    def _reap(self) -> None:
        cutoff = time.monotonic() - PRESENCE_TTL_S
        for subscription_id, claim in list(self.claims.items()):
            if claim.seen_at < cutoff:
                del self.claims[subscription_id]

    # -- the file ----------------------------------------------------------

    def _prune_dead_records(self) -> None:
        """Unlink the sibling records this publisher can PROVE dead (R15).

        WHY A WRITER, AND WHY NOT THE READER. A reader reaps a dead record in
        the ANSWER (``presence._load_record``), which is right — it must not
        delete a lease that belongs to a process which may be starting up again
        under the same pid — but it means nothing ever removes the file. The
        repo restarts serve daemons on build drift by design, so every process
        that dies without reaching ``close()`` leaves one behind for good, and
        every reader pays for all of them: a readdir plus one small read each,
        on the announce path and on every banner decision. A PUBLISHER may
        prune, because it is the only kind of process that owns a record here
        and it can prove death with the reader's own two rules plus an age.

        TWO GUARDS, because this is the one operation in this class that can
        take a SIBLING's lease away:

        * never this publisher's own record (that is ``close``'s business), and
        * the entry is re-identified between the decision and the unlink, so a
          record a live sibling REPLACED in that window is left alone. The
          staged write ends in ``os.replace``, which changes the inode, so an
          inode/mtime change is exactly "somebody rewrote this while I was
          reading it" — and without that check, a sweep would race the very
          revocation the per-instance layout exists to prevent.

        Nothing here touches the DIRECTORY, only individual entries, and every
        failure is suppressed: an unlink is atomic, so a crash between two of
        them leaves a directory the next publisher can still read and write in
        full.

        THE BOUNDARY IS THE READER'S LIVE-SET, NOT "CAN I PARSE IT" (review
        round 3, N6 — this used to claim no malformed entry is ever deleted,
        which the `pid > 0` conjunct below already contradicted). An entry that
        does not parse into a mapping, or whose ``pid``/``heartbeat_at`` are not
        numeric, is LEFT ALONE: no writer in this repo produces that shape, so
        this loop cannot attribute it to a process and cannot call it dead,
        and a reader answers it as absent in the meantime. A record that DOES
        parse and positively declares no live pid — ``pid`` missing, zero or
        negative, resolved as ``int(data.get("pid") or 0)``, the same spelling
        `presence._load_record` uses — or silence past
        :data:`DEAD_RECORD_AGE_S` is unlinked on the first beat, and that is
        safe for exactly the reason the reader's own rule is safe: `pid <= 0`
        can never satisfy the reader's liveness conjunct, so no reader can be
        holding that record as live.

        The keep-set is deliberately WIDER than the reader's: two TTLs of
        silence here against one in `_load_record`, so a record a reader could
        still answer as live is never even a candidate for deletion. Anything
        that changes how either side resolves `pid` — a schema that stops
        writing it, a reader that stops requiring it — has to change BOTH, or
        this sweep becomes the revocation path the inode check below exists to
        prevent.
        """
        try:
            entries = list(delivery_dir(self.root).glob("*.json"))
        except OSError:
            return
        own = self._record_path()
        cutoff = time.time() - DEAD_RECORD_AGE_S
        for path in entries:
            if path == own:
                continue
            try:
                before = path.stat()
                data: Any = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            try:
                pid = int(data.get("pid") or 0)
                heartbeat = float(data.get("heartbeat_at") or 0.0)
            except (TypeError, ValueError):
                continue
            # The reader's two rules, with the age standing in for them: a
            # publisher that is alive and beating every PRESENCE_BEAT_S never
            # reaches this cutoff, and a pid that is gone prunes at once.
            if pid > 0 and pid_alive(pid) and heartbeat >= cutoff:
                continue
            try:
                after = path.stat()
                if (after.st_ino, after.st_mtime_ns) != (before.st_ino, before.st_mtime_ns):
                    continue
                path.unlink()
            except OSError:
                continue

    def _should_prune(self) -> bool:
        now = time.monotonic()
        with self._lock:
            if self._last_pruned_at != 0.0 and (now - self._last_pruned_at) < PRUNE_INTERVAL_S:
                return False
            self._last_pruned_at = now
            return True

    def _write(self, *, expected_gen: int | None = None, prune: bool = True) -> None:
        """Materialise this instance's record, or withdraw it when nothing is left.

        Written on every change AND on the beat, so a reader's 45 s TTL is
        always three missed beats away rather than one slow moment away.

        ONE RECORD PER PROCESS (R6). The payload is this server's own assertion
        about its own live subscriptions; it is not a machine-wide answer, and
        the reader is what unions several of them. So there is no cross-process
        state to merge here, and no writer can clobber another's.

        Disk I/O is serialised strictly under ``self._io_lock`` while
        ``self._lock`` is taken only for brief in-memory snapshots/checks, so
        concurrent MainThread readers (``claims_snapshot``, ``present``,
        ``kinds``) and in-memory claim updates never block on filesystem calls,
        yet a stale worker write can never resurrect a dropped or closed record.
        """
        with self._io_lock:
            with self._lock:
                if self._closed:
                    return
                gen = self._write_gen if expected_gen is None else expected_gen
                if gen != self._write_gen:
                    return
                claims = list(self.claims.values())
                kinds = sorted(
                    {kind for claim in claims if claim.can_notify for kind in claim.kinds}
                )
            # BEFORE the early return below: a publisher whose own claims have all
            # gone is still the right process to sweep a sibling that died without
            # cleaning up, so the sweep must not depend on this instance having
            # anything to say. Hot request paths pass ``prune=False``; periodic
            # beats and sync callers sweep throttled by ``PRUNE_INTERVAL_S``.
            if prune and self._should_prune():
                self._prune_dead_records()
            if not claims:
                with self._lock:
                    if self._closed or self._write_gen != gen:
                        return
                try:
                    self._record_path().unlink()
                except OSError:
                    pass
                return

            # Staged in the record's OWN directory so the replace stays on one
            # filesystem, and created 0700 with the parent. THIS is the writer, so
            # this is where the directory is asked for (see ``presence.delivery_dir``).
            directory = ensure_delivery_dir(self.root)
            # The newest claim's window is the one reported: one app, one window
            # (a second instance is refused by the app itself), so "which window is
            # attended" has exactly one answer within this process, and picking the
            # freshest beat makes a replacement window's state take effect
            # immediately.
            newest = max(claims, key=lambda claim: claim.seen_at)
            now_wall = time.time()
            payload: dict[str, Any] = {
                "pid": os.getpid(),
                "instance_id": self.instance_id,
                "can_notify": any(claim.can_notify for claim in claims),
                "can_notify_kinds": kinds,
                "subscribers": len(claims),
                "window": {
                    "exists": newest.has_window,
                    "focused": newest.focused,
                    "visible": newest.visible,
                    "minimized": newest.minimized,
                },
                # NO SESSION WITHOUT A WINDOW. A windowless app is not displaying
                # anything, and a reader that honoured a stale id would treat a
                # closed window's last conversation as "on screen" — suppressing
                # the banner for the one session the user cannot see (round 1, m2).
                "session_id": (
                    newest.session_id if newest.has_window and newest.can_notify else ""
                ),
                "written_at": now_wall,
                "heartbeat_at": now_wall,
            }
            # ADR 0008: one entry per claim that sent desk fields, unioned by the
            # reader and judged per entry ("any"). The key is OMITTED, not empty,
            # when no claim reported, so a legacy-only server writes today's record
            # byte-for-byte and the reader's legacy fallback is unambiguous.
            desk = [claim.desk.as_record() for claim in claims if claim.desk is not None]
            if desk:
                payload["desk"] = desk
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=".delivery.", suffix=".tmp")
            published = False
            try:
                with os.fdopen(fd, "w") as handle:
                    json.dump(payload, handle)
                os.chmod(tmp, 0o600)
                with self._lock:
                    if self._closed or self._write_gen != gen:
                        return
                os.replace(tmp, self._record_path())
                published = True
            finally:
                if not published:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
