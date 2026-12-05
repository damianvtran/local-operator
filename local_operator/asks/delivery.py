"""Getting a SAVED answer to the one process allowed to deliver it: the owner.

WHY THIS MODULE EXISTS (``docs/design/ask-answer-hold.md`` §2.3–§2.4, §3). An
answer saved by :mod:`local_operator.asks.admission` is on disk and acknowledged
before any owner hears of it. Delivery — the ``ask-response-<id>`` transcript
row — stays the owner's alone: it tracks what it has handed out in memory and
republishes its wake list over outside edits, so a second deliverer would be a
second writer. What a saving process may do is make sure an owner LOOKS:

* **A live owner that takes the settlement lock** is nudged (payload-free
  ``ask_reconcile``), best-effort and off the request path. A lost nudge costs
  one owner tick, because the owner checks its own hint on the live-inbox tick.
* **No owner, not parked:** one ordinary ``AskErrand`` engage per session,
  coalesced. The boot reconcile reads the log; nothing is sent after it.
* **Parked or deliberately stopped:** nothing. The answer is held until the
  operator resumes the conversation, and the stop marker is never touched.
* **A live owner that does NOT advertise the discipline** is never written
  behind in the first place (:func:`owner_state` is the eligibility check the
  saving route asks BEFORE it saves).

NO CLOCK OF ITS OWN. There is no retry timer, attempt counter, cap or TTL here:
an engage that fails leaves the hint in place, and the hint is picked up again
by the triggers that already exist — the next press, daemon startup, the
orphan-maintenance pass, and the owner's own boot whenever it next starts.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from local_operator.asks import admission, store

logger = logging.getLogger(__name__)

OwnerState = Literal["absent", "participant", "legacy"]


def owner_state(config_dir: Path | str, session_id: str) -> tuple[OwnerState, Any]:
    """Whether a live writer exists for ``session_id``, WITHOUT dialling it.

    * ``absent`` — no live pid claims the session and no live or wedged record
      names it. An older log is admissible: nothing is writing beside us.
    * ``participant`` — every live/wedged record for it advertises BOTH the
      settlement lock (``ask-settle-lock-v1``) and the live-inbox tick the hint
      check rides (``live-inbox-v1``); the record is returned for the nudge.
    * ``legacy`` — a live writer we cannot prove takes the lock: an older
      build, a TUI-hosted owner with no tick, a record stamped with another
      session mid-rebind, or a claimed pid with no readable record at all.
      NEVER saved behind; the caller keeps its live path.

    A STALE HEARTBEAT IS STILL A WRITER: ``wedged`` means the pid is alive and
    has not beaten recently, which is exactly the stalled owner a hold is for,
    so its capabilities are read from the record like a live one's. Blocking
    file I/O: call it off the event loop.
    """
    from local_operator.resume import live_runtime_pid
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import (
        ASK_SETTLEMENT_CAPABILITY,
        LIVE_INBOX_CAPABILITY,
    )

    root = Path(config_dir)
    claimed = live_runtime_pid(root, session_id)
    try:
        scanned = registry.scan(root, reap=False)
    except OSError:
        # An unreadable registry proves nothing about who is writing.
        return "legacy", None
    writers = [
        record
        for record, state in scanned
        if state in ("live", "wedged")
        and (
            getattr(record, "session_id", "") == session_id
            or (claimed is not None and getattr(record, "pid", None) == claimed)
        )
    ]
    if not writers:
        return ("legacy", None) if claimed is not None else ("absent", None)
    needed = {ASK_SETTLEMENT_CAPABILITY, LIVE_INBOX_CAPABILITY}
    for record in writers:
        if getattr(record, "session_id", "") != session_id:
            return "legacy", None
        if not needed <= set(getattr(record, "capabilities", None) or ()):
            return "legacy", None
    if claimed is not None and all(getattr(record, "pid", None) != claimed for record in writers):
        return "legacy", None
    newest = max(writers, key=lambda record: float(getattr(record, "started_at", 0.0) or 0.0))
    return "participant", newest


def parked(config_dir: Path | str, session_id: str) -> bool:
    """Whether the operator put this conversation down on purpose.

    Two durable markers, either is enough: the wake index's park
    (``stopped_at``/``held_at``, the one predicate every supervisor decision
    uses) and a DELIBERATE stop marker in the conversation directory. A parked
    conversation must not be started by an answer — "stopped, leave it alone"
    outranks "deliver soon", and the answer is not lost by waiting.
    """
    from local_operator.session.runtime.registry import read_stop_marker
    from local_operator.wakes.store import is_held
    from local_operator.wakes.store import read_entry as read_wake_entry

    root = Path(config_dir)
    try:
        if is_held(read_wake_entry(root, session_id)):
            return True
    except Exception:  # noqa: BLE001 — unprovable is "parked": never boot on a guess
        logger.debug("ask holds: unreadable wake entry for %s", session_id, exc_info=True)
        return True
    marker = read_stop_marker(store.session_dir(root, session_id))
    return bool(isinstance(marker, dict) and marker.get("deliberate"))


def _durable_cwd(config_dir: Path, session_id: str) -> str:
    """The directory the session recorded for itself, or ``""`` (never HOME)."""
    from local_operator.session.runtime.launch import _durable_cwd_for_restart

    return _durable_cwd_for_restart(config_dir, session_id)


async def _nudge(config_dir: Path, session_id: str, record: Any) -> None:
    """One authenticated, payload-free ``ask_reconcile`` to a live owner."""
    from local_operator.mobile.attach_client import AttachClient

    client = AttachClient(lambda projection: None, lambda reason: None)
    try:
        await client.connect(record, session_id)
        await client.ask_reconcile()
    finally:
        client.close()


async def _engage(config_dir: Path, session_id: str, cwd: str) -> None:
    """Start the cold owner with the ordinary ask errand; its boot does the rest."""
    from local_operator.session.runtime.launch import AskErrand, engage_runtime

    await engage_runtime(session_id, cwd, AskErrand(), config_dir=config_dir)


class HoldDispatcher:
    """One process's saved-answer delivery scheduling. Holds no answers.

    COALESCED PER SESSION: at most one pass is in flight for a session, and a
    notification that arrives during it is folded into ONE follow-up pass (the
    hint may have been re-armed by a second saved answer). Passes are
    idempotent — each starts from the hint on disk — so the worst a duplicate
    can cost is a second look.

    ``nudge`` and ``engage`` are injectable for the tests that need to hold
    them at a barrier; production uses the real dial and the real engage.
    """

    def __init__(
        self,
        config_dir: Path | str,
        *,
        nudge: Callable[[Path, str, Any], Awaitable[None]] = _nudge,
        engage: Callable[[Path, str, str], Awaitable[None]] = _engage,
        sealed: Callable[[Path, str], bool] | None = None,
    ) -> None:
        self._root = Path(config_dir)
        self._nudge = nudge
        self._engage = engage
        self._sealed = sealed
        self._flights: dict[str, asyncio.Task[None]] = {}
        self._again: set[str] = set()
        #: The working directory a caller already resolved for a session, for
        #: the cold engage when the index entry has none to offer.
        self._cwd: dict[str, str] = {}

    @property
    def root(self) -> Path:
        """The config root this dispatcher serves (one dispatcher per root)."""
        return self._root

    def notify(self, session_id: str, *, cwd: str = "") -> None:
        """Schedule a delivery pass for ``session_id``. Returns immediately.

        Called AFTER the receipt is decided, never awaited by a request: the
        whole point is that Submit does not wait for an owner.
        """
        if cwd:
            self._cwd[session_id] = cwd
        flight = self._flights.get(session_id)
        if flight is not None and not flight.done():
            self._again.add(session_id)
            return
        try:
            task = asyncio.get_running_loop().create_task(self._run(session_id))
        except RuntimeError:
            return  # no loop: the owner's boot and the next startup recover it
        self._flights[session_id] = task
        task.add_done_callback(lambda done, sid=session_id: self._done(sid, done))

    def recover(self) -> None:
        """Schedule a pass for every hinted session (startup, maintenance)."""
        for session_id in store.hinted_sessions(self._root):
            self.notify(session_id)

    def _done(self, session_id: str, task: asyncio.Task[None]) -> None:
        if self._flights.get(session_id) is task:
            del self._flights[session_id]
        if not task.cancelled() and task.exception() is not None:
            # The hint is still there; nothing is lost, only not yet delivered.
            logger.warning(
                "ask holds: delivery pass for %s failed (%s); the hint keeps it",
                session_id,
                type(task.exception()).__name__,
            )
        if session_id in self._again:
            self._again.discard(session_id)
            self.notify(session_id)

    async def drain(self) -> None:
        """Wait for the passes in flight (tests)."""
        while self._flights:
            await asyncio.gather(*list(self._flights.values()), return_exceptions=True)

    async def close(self) -> None:
        """Cancel the passes in flight (backend shutdown). Loses nothing.

        A pass can be parked on a stalled owner's dial for that dial's whole
        envelope, and a backend must not wait for it to exit. Cancelling is
        safe because a pass owns no state: the hint on disk is what the next
        startup's :meth:`recover` — and the owner's own tick — reads.
        """
        self._again.clear()
        flights = list(self._flights.values())
        for flight in flights:
            flight.cancel()
        if flights:
            await asyncio.gather(*flights, return_exceptions=True)

    async def _run(self, session_id: str) -> None:
        root = self._root
        if not await asyncio.to_thread(store.has_delivery_hint, root, session_id):
            self._cwd.pop(session_id, None)  # delivered: nothing left to engage for
            return
        # A hint with no hold (an admission that refused after installing it,
        # or a conversation since deleted) is cleared here; a hint with a
        # marked answer survives, because only the owner can prove delivery.
        if await asyncio.to_thread(admission.settle_hint, root, session_id):
            self._cwd.pop(session_id, None)
            return
        # ELIGIBILITY IS RE-ASKED AT LAUNCH, not remembered from the press: a
        # conversation can be sealed, parked or claimed between the two.
        if self._sealed is not None and await asyncio.to_thread(self._sealed, root, session_id):
            return
        state, record = await asyncio.to_thread(owner_state, root, session_id)
        if state == "participant":
            await self._nudge(root, session_id, record)
            return
        if state == "legacy":
            # A writer appeared that cannot be told to look. Its own next
            # reconcile (turn start, boot) reads the log; never take it over.
            return
        if await asyncio.to_thread(parked, root, session_id):
            return
        entry = await asyncio.to_thread(store.read_entry, root, session_id)
        cwd = str((entry or {}).get("cwd") or "") or self._cwd.get(session_id, "")
        if not cwd:
            # An index rebuilt from the log (a lost or never-written entry) has
            # no ``cwd``, and a dispatcher replaced since the press has no memory
            # of one. The session's OWN durable record is still not a guess: the
            # same resolver a respawn uses (desktop marker, then the code-request
            # ledger), accepted only when the directory still exists.
            cwd = await asyncio.to_thread(_durable_cwd, root, session_id)
        if not cwd:
            # Nothing durable says where this conversation runs, and a runtime
            # started in a guessed directory is worse than a held answer: the
            # operator's next open of the conversation delivers it.
            logger.info("ask holds: no working directory for %s; held until opened", session_id)
            return
        await self._engage(root, session_id, cwd)


__all__ = ["HoldDispatcher", "OwnerState", "owner_state", "parked"]
