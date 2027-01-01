"""Authenticated bootstrap idle_protocol=quiet-v1, never a public runner command.

Heartbeat's idle_quiet + opaque idle_epoch are *samples*, not stop requests.
The service times consecutive fresh samples itself (not last_activity_at or
client time), resetting on epoch change, gaps, nonquiet or intervening work.
An idle_offer is revocable and does not change admission. Both the fresh mirror
and the verified pair /sync carry that offer before one heartbeat may commit.
The server must CAS the exact generation, segment, still-running owner, epoch,
head and session snapshot ID together with the no-work/no-command/no-answer
fence and hibernation (never a roll). Abort must durably defeat even a late
commit, or replay committed. Expiry or a transport error is not an abort.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

_ID = re.compile("[0-9a-f]{32}")


class RunnerIdle:
    def __init__(self, runner: Any, pid: int | None) -> None:
        self.runner = runner
        self.pid = pid
        self._seq = 0
        self.offer = ""
        self.committing = False
        self.committed = False
        self.checkpoint = asyncio.Lock()
        self.released = asyncio.Event()
        self.released.set()

    def _clear(self) -> bool:
        s = self.runner.state
        return (
            s.session_status == "running"
            and not s.active_turn
            and not s.tool_processes
            and not s.queue_depth
            and not s.delivered_pending_ack
            and not s.supervisor_stopping
            and not s.drain_event.is_set()
            and not s.terminal
            and not self.checkpoint.locked()
        )

    def _matched(self) -> bool:
        # Use the same active incarnation as the mobile prompt route. Discovery
        # alone is untrusted; the PID-bound private channel must ALSO agree.
        from local_operator.mobile.daemon import _entry_for_session
        from local_operator.session.runtime import registry

        r = self.runner
        entry = _entry_for_session(r._daemon, r.state.daemon_session_id)
        if entry is None or entry.degraded or not entry.ready.is_set():
            return False
        record = entry.record
        return (
            record.pid == self.pid
            and not record.leaving
            and not record.pending
            and not record.pending_queued
            and not record.busy
            and 0 <= time.time() - record.heartbeat_at <= registry.HEARTBEAT_TIMEOUT_S
        )

    async def _owner(self, action: str, **proof: str) -> dict[str, Any]:
        s = self.runner.state
        try:
            if action != "release" and not self._matched():
                return {}
            reply = await self.runner._daemon.cloud_requests.idle(
                s.daemon_session_id, self.pid, action, **proof
            )
            return reply if action == "release" or self._matched() else {}
        except Exception:  # A missing or stale owner can never attest quiet.
            return {}

    def _stamp(self, body: dict[str, Any]) -> None:
        # One sequence per negotiated boot, consumed at dispatch even on a
        # lost response. Commit and each abort are new requests, not replays.
        self._seq += 1
        s = self.runner.state
        body.update(
            cloud_session_id=s.cloud_session_id,
            active_generation=s.active_generation,
            daemon_session_id=s.daemon_session_id,
            idle_seq=self._seq,
        )

    async def heartbeat(self, body: dict[str, Any]) -> None:
        r, s = self.runner, self.runner.state
        body["idle_quiet"] = False
        if self.offer:
            # A lost response leaves the admission gate closed. Reconcile the
            # same offer; never infer rollback from absence or local expiry.
            await self._decide(body)
            return
        turn = s.turn_counter
        epoch = (await self._owner("probe")).get("epoch") if self._clear() else None
        if self._clear() and isinstance(epoch, str) and _ID.fullmatch(epoch):
            body.update(idle_quiet=True, idle_epoch=epoch, last_activity_unix=0)
        self._stamp(body)
        payload = await r._send_heartbeat(body)
        if not payload or not body["idle_quiet"] or not self._clear() or s.turn_counter != turn:
            return
        offer = payload.get("idle_offer")
        if (
            not isinstance(offer, str)
            or not _ID.fullmatch(offer)
            or "idle_result" in payload
            or payload.get("should_hibernate") is not False
            or payload.get("should_drain_for_roll") is not False
        ):
            return
        proof = {"epoch": epoch, "offer": offer}
        self.offer = offer
        self.released.clear()
        try:
            if await self._owner("reserve", **proof) != proof or not self._clear():
                return
            # Do not extend a reservation to get a checkpoint. Normal Stop,
            # cancellation and provider revocation keep their existing priority.
            async with asyncio.timeout(35):
                if not await r._post_turn_mirror(final=True, idle_offer=offer):
                    return
                if not self._clear() or not await r._upload_snapshot_pair(
                    force=True, idle_offer=offer
                ):
                    return
            if not self._clear() or await self._owner("seal", **proof) != proof:
                return
            if not self._clear() or s.turn_counter != turn:
                return
            self.committing = True  # before first possible dispatch
            await self._decide(body, snapshot=s.latest_snapshot_pair["session_snapshot_id"])
        finally:
            if not self.committing and self.offer:
                # No server commit could have been sent; local release is safe.
                await self._owner("release", offer=offer)
                self.offer = ""
                self.released.set()

    async def _decide(self, body: dict[str, Any], *, snapshot: str | None = None) -> None:
        r = self.runner
        decision = dict(
            body,
            idle_offer=self.offer,
            idle_action="abort",
            idle_quiet=False,
            last_activity_unix=int(time.time()),
        )
        decision.pop("idle_epoch", None)
        if snapshot:
            decision.update(
                idle_action="commit",
                idle_epoch=body["idle_epoch"],
                idle_quiet=True,
                last_activity_unix=0,
                idle_snapshot_id=snapshot,
                snapshot_dirty=False,
            )
        self._stamp(decision)
        status, reply, _ = await r.control.post("heartbeat", decision, timeout=10.0)
        if status == 401:
            r._revoke_now()
            return
        if (
            status != 200
            or not isinstance(reply, dict)
            or reply.get("idle_offer") != self.offer
            or reply.get("should_drain_for_roll") is not False
        ):
            return
        if reply.get("idle_result") == "committed" and reply.get("should_hibernate") is True:
            self.committed = True
            r.state.begin_drain("idle_hibernate")
        elif reply.get("idle_result") == "aborted":
            if type(reply.get("should_hibernate")) is not bool:
                return
            if await self._owner("release", offer=self.offer) == {"released": self.offer}:
                self.offer = ""
                self.committing = False
                self.released.set()
            if reply["should_hibernate"]:
                r.state.begin_drain("server_hibernate")  # independent, explicit Stop
