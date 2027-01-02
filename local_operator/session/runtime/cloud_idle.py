"""Live Cloud owner proof. No public operation, content or permission verdict."""

from __future__ import annotations

import asyncio
import os
import secrets
import threading
import time
from typing import Any

from local_operator.asks import store


def _questions_clear(h: Any) -> bool:
    # The projection is capped; a torn row or an undelivered answer must not
    # disappear when the history-only restore drops the decision log.
    q = h._session.ask_queue()
    if q is None or h._queued_asks_open or h._projection.asks_open or h._projection.location_prompt:
        return False
    try:
        store.asks_log_path(q.session_dir).stat()
    except FileNotFoundError:
        return not q.records()
    events = store.read_complete_events(q.session_dir)
    if events is None:
        return False
    for row in q._fold_events(events, q._now()):
        if store.is_outstanding(row["status"]):
            return False
        # A local withdrawal never injects a row. Relay settlement still
        # owes its own note, and dismissal may owe a response or a notice.
        if row["delivered"] is not True:
            if "relay" in row or store.expected_row_ids(row):
                return False
            if row["status"] not in (
                store.STATUS_WITHDRAWN,
                store.STATUS_DISMISSED,
                store.STATUS_EXPIRED,
            ):
                return False
    return True


def _quiet(live: Any) -> bool:
    h = live.handle
    s = h._session
    wake, monitor, jobs = s.wake_scheduler, s.monitor_scheduler, s.jobs
    now = monitor._now()
    # is_busy is a veto, not evidence: the normal reaper expressly tolerates
    # distant schedules and the job manager settles before delivering results.
    if (
        h.is_busy() is not False
        or h._fold.pending_requests()
        or h._pending_futures
        # Unavailable cards are retained receipts, not pending decisions.
        or h._pending_question_ids
        or live.protected_blocking
        or live._lock.locked()
        or h._name_in_flight()
        or h._command_reservations._commands
        or h._steer_admission_lock.locked()
        or h._prompt_queue
        or s.queued_steering()
        or s._turn_lock.locked()
        or s._journal_lock.locked()
        or s._checkpoint_pending
        or s.is_streaming
        or s._in_turn_active_tools
        or s._compacting
        or s._pending_compaction
        or s._compaction_pass_in_flight
        or s._idle_committing
        or s._advisor_in_flight
        or s._idle_timer is not None
        or s._owned_work_closing
        or s._pending_site_requests
        or s._pending_shell_records
        or s._pending_body_turn
        or s._pending_body_followup_again
        or s._descendant_cleanup_failures
        or s._profile_result_waiters
        or getattr(s._stream_fn, "child_model_requests_in_flight", False)
        or s._holding_job_results
        or s._held_job_receipt_lock.locked()
        or s._held_for_this_runtime
        or s._deferred_job_results
        or s._tracked_held_job_results
        or s._pending_held_job_stops
        or jobs.queued_ids()
        or jobs.unresolved_scope_ids()
        or jobs.turn_holds()
        or jobs._deliveries_in_flight
        or jobs._pending_cleanups
        or any(j.status not in ("completed", "cancelled", "failed") for j in jobs.list())
        or s._schedules_deferred
        or wake.disposed
        or wake.schedules
        or wake.pending_ids()
        or wake._write_lock.locked()
        or wake._missed
        or s._live_final_wakes
        or s._parked_wakes
        or s._missed_wake_occurrences
        or s._resume_catchup_entries
        or s._resume_catchup_text
        or monitor.disposed
        or monitor._inflight
        # Use the scheduler's active rule, not next_due_at: a missing next
        # tick on an unexpired monitor is not proof that it has retired.
        or any(monitor._is_active(entry, now) for entry in monitor._entries.values())
        or monitor._write_lock.locked()
        or monitor._classify_lock.locked()
    ):
        return False
    tasks = (
        *s._background_tasks,
        *h._background_tasks,
        *jobs._tasks.values(),
        *wake._tick_tasks,
        *monitor._tick_tasks,
        *monitor._check_tasks,
        s._turn_task,
        s._keepalive_fire_task,
        s._compaction_pass_task,
        s._idle_task,
        s._parked_wake_task,
        s._pending_body_followup_task,
        h._prompt_drain_task,
        h._completion_task,
        s._subagent_roster_writer,
    )
    return all(task is None or task.done() for task in tasks) and _questions_clear(h)


class OwnerIdle:
    """One owner loop; the runtime socket reader can be on a different thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._admissions = 0
        self._revision: tuple[int, ...] | None = None
        self._epoch: str | None = None
        self._offer: str | None = None
        self._released: str | None = None
        self._publishing = False
        self._sealed = False

    def invalidate(self) -> None:
        # An approval can open and settle entirely between two samples.
        self._epoch = None

    def enter(self) -> None:
        # Cover all mutations, including slash/schedule ops which do not enter
        # the normal prompt queue. Never hold this lock over an await.
        with self._lock:
            if self._offer:
                from local_operator.session.errors import RuntimeRetiring

                raise RuntimeRetiring()
            self._admissions += 1
            self._epoch = None

    def leave(self) -> None:
        with self._lock:
            self._admissions -= 1

    def exchange(self, live: Any, op: dict[str, Any]) -> dict[str, Any]:
        h = live.handle
        s = h._session
        if (
            op.get("pid") != os.getpid()
            or op.get("sid") != s.session_id
            or op.get("cloud") != live.session_id
            or op.get("generation") != live.generation
            or h._cloud_requests is not live
            or asyncio.get_running_loop() is not h._loop
        ):
            return {}
        action, offer = op["idle"], op.get("offer")
        with self._lock:
            if action == "release":
                # A terminal server abort can outlive its local release reply.
                # Reissue that receipt only, never reopen another reservation.
                if offer and offer == self._released and not self._offer:
                    return {"released": offer}
                # Only the supervisor knows whether the tagged pair left the
                # process. A late seal is not evidence of a terminal decision.
                if self._publishing and op.get("outcome") != "aborted":
                    if self._sealed or op.get("outcome") != "unpublished":
                        return {}
                if (
                    offer
                    and offer == self._offer
                    and h._retiring_cause == "cloud-idle"
                    and h.end_retire()
                ):
                    self._offer = self._epoch = None
                    self._publishing = self._sealed = False
                    self._released = offer
                    return {"released": offer}
                return {}
            try:
                held = (
                    self._offer
                    and self._offer == offer
                    and h._exit_committed
                    and h._retiring_cause == "cloud-idle"
                    and not h._draining
                    and not h._disposing
                    and not h._updating
                    and not h._gates_closed_for_exit
                )
                # This private deadline is independent of the request-write
                # preamble, which stays zero for a read-only session. Release
                # above remains possible after expiry to undo a reservation.
                cutoff = op.get("idle_cutoff_ns")
                if (
                    type(cutoff) is not int
                    or time.monotonic_ns() >= cutoff
                    or live._disconnected
                    or not (held if action in ("publish", "seal") else live._live())
                ):
                    self._epoch = None
                    return {}
                # Being able to answer on the exact owner loop is independent
                # of being quiet. A roll probe cannot read or reserve an epoch.
                if action == "roll_probe":
                    return {"live": True}
                if self._admissions or not _quiet(live):
                    self._epoch = None
                    return {"live": True} if action == "probe" else {}
                if action == "publish" and held and not self._publishing:
                    # Fence BEFORE acknowledging permission to publish. Neither
                    # EOF nor an unobserved seal can reopen a published offer.
                    self._publishing = True
                    return {"publishing": offer}
                revision = (
                    s._owner_turn_admission,
                    s._turn_generation,
                    live._epoch,
                    s.jobs._projection_revision.value,
                )
                if self._revision != revision or not self._epoch:
                    self._revision, self._epoch = revision, secrets.token_hex(16)
                if action == "probe":
                    return {"live": True, "epoch": self._epoch}
                if not offer or op.get("epoch") != self._epoch:
                    return {}
                if action == "reserve" and not self._offer and h.begin_retire("cloud-idle"):
                    self._offer = offer
                elif action == "seal" and held and self._publishing:
                    self._sealed = True
                else:
                    return {}
                return {"epoch": self._epoch, "offer": offer}
            except Exception:  # Missing evidence is never an affirmative sample.
                self._epoch = None
                return {}

    def disconnect(self, h: Any) -> None:
        # Publication can precede the seal, even if its HTTP reply is lost.
        with self._lock:
            if self._offer and not self._publishing and h._retiring_cause == "cloud-idle":
                if h.end_retire():
                    self._offer = self._epoch = None
