"""Authenticated bootstrap idle_protocol=quiet-v1, never a public runner command.

Heartbeat's idle_quiet + opaque idle_epoch are *samples*, not stop requests.
An owner can be live and busy. Only the bound child's exit future can prove
exit. Neither a stale registration nor silence on the socket is an exit.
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

    def _clear(self, *, checkpointing: bool = False) -> bool:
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
            and (checkpointing or not self.checkpoint.locked())
        )

    def _matched(self, *, quiet: bool) -> bool:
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
            and (not quiet or not (record.pending or record.pending_queued or record.busy))
            and 0 <= time.time() - record.heartbeat_at <= registry.HEARTBEAT_TIMEOUT_S
        )

    async def _owner(self, action: str, **proof: str) -> dict[str, Any]:
        s = self.runner.state
        try:
            relay = self.runner._daemon.cloud_requests
            if relay.session_id != s.cloud_session_id or relay.generation != s.active_generation:
                return {}
            quiet = action in ("reserve", "publish", "seal")
            if action != "release" and not self._matched(quiet=quiet):
                return {}
            clear = action == "probe" and self._matched(quiet=True)
            reply = await relay.idle(s.daemon_session_id, self.pid, action, **proof)
            if action != "release" and not self._matched(quiet=quiet):
                return {}
            if action == "probe" and not (clear and self._matched(quiet=True)):
                reply.pop("epoch", None)
            return reply
        except Exception:  # A missing or stale owner can never attest quiet.
            return {}

    def _exited(self) -> bool:
        s = self.runner.state
        relay = getattr(self.runner._daemon, "cloud_requests", None)
        return (
            relay is not None
            and getattr(relay, "session_id", None) == s.cloud_session_id
            and getattr(relay, "generation", None) == s.active_generation
            and relay.child_exited(s.daemon_session_id, self.pid) is True
        )

    def _stamp(self, body: dict[str, Any], *, live: bool) -> None:
        # One sequence per negotiated boot, consumed at dispatch even on a
        # lost response. Commit and each abort are new requests, not replays.
        self._seq += 1
        s = self.runner.state
        body.update(
            cloud_session_id=s.cloud_session_id,
            active_generation=s.active_generation,
            daemon_session_id=s.daemon_session_id,
            idle_seq=self._seq,
            idle_owner="exited" if self._exited() else "live" if live else "unknown",
        )

    async def roll_live(self) -> bool:
        # The last live beat is a prerequisite, not a transferable lease: a
        # child can die while we upload the final pair. Probe again at handoff.
        if self.offer or self.runner.state.terminal:
            return False
        reply = await self._owner("roll_probe")
        return reply.get("live") is True and not self.runner.state.terminal and not self._exited()

    async def start_roll(self, body: dict[str, Any]) -> bool:
        # Refresh immediately before /sync draining, including at the local
        # watchdog boundary where request/quiet authority has already expired.
        body["idle_quiet"] = False
        self._stamp(body, live=await self.roll_live())
        reply = await self.runner._send_heartbeat(body)
        return bool(
            body["idle_owner"] == "live"
            and reply
            and reply.get("should_hibernate") is False
            and type(reply.get("should_drain_for_roll")) is bool
            and "idle_offer" not in reply
            and not self._exited()
        )

    async def fence_publication(self, offer: str) -> bool:
        # The final checkpoint holds the writer lock. Don't dispatch unless
        # the same owner has fenced EOF first. Mark uncertainty synchronously
        # with accepting that receipt, before yielding to the HTTP transport.
        if not self._clear(checkpointing=True) or await self._owner("publish", offer=offer) != {
            "publishing": offer
        }:
            return False
        if not self._clear(checkpointing=True) or self.offer != offer:
            return False
        self.committing = True
        return True

    async def heartbeat(self, body: dict[str, Any]) -> None:
        r, s = self.runner, self.runner.state
        body["idle_quiet"] = False
        if self.offer:
            # A lost response leaves the admission gate closed. Reconcile the
            # same offer; never infer rollback from absence or local expiry.
            await self._decide(body)
            return
        turn = s.turn_counter
        clear = self._clear()
        probe = await self._owner("probe")
        if s.supervisor_stopping:
            return  # Don't supersede the drain's last live beat with a cancelled probe.
        live = probe.get("live") is True
        epoch = probe.get("epoch")
        if (
            clear
            and live
            and self._clear()
            and s.turn_counter == turn
            and isinstance(epoch, str)
            and _ID.fullmatch(epoch)
        ):
            body.update(idle_quiet=True, idle_epoch=epoch, last_activity_unix=0)
        self._stamp(body, live=live)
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
        snapshot = None
        try:
            if await self._owner("reserve", **proof) != proof or not self._clear():
                return
            # Do not extend a reservation to get a checkpoint. Normal Stop,
            # cancellation and provider revocation keep their existing priority.
            async with asyncio.timeout(35), self.checkpoint:
                if not await r._post_turn_mirror(final=True, idle_offer=offer):
                    return
                if not self._clear(checkpointing=True):
                    return
                pair = await r._upload_snapshot_pair(force=True, idle_offer=offer)
                if not pair:
                    return
            if not self._clear() or await self._owner("seal", **proof) != proof:
                return
            if not self._clear() or s.turn_counter != turn:
                return
            snapshot = pair["session_snapshot_id"]
        except TimeoutError:
            # A timeout can lose the receipt even after durable publication.
            pass
        finally:
            if self.committing:
                # After dispatch of the pair, even a failed seal needs an
                # explicit abort. Never let a later sample supersede the CAS.
                if not s.terminal:
                    await self._decide(body, snapshot=snapshot)
            elif self.offer:
                # Before pair dispatch no server decision can be outstanding.
                await self._owner("release", offer=offer, outcome="unpublished")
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
        # Only the immediately preceding seal proves a live commit. An abort
        # (including replay) must not reuse the original sample's evidence.
        self._stamp(decision, live=bool(snapshot))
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
            # The exact reaped child has no latch to reopen. Socket loss
            # without reaping is different: continue replaying the receipt.
            if decision["idle_owner"] == "exited" or await self._owner(
                "release", offer=self.offer, outcome="aborted"
            ) == {"released": self.offer}:
                self.offer = ""
                self.committing = False
                self.released.set()
            if reply["should_hibernate"]:
                r.state.begin_drain("server_hibernate")  # independent, explicit Stop
