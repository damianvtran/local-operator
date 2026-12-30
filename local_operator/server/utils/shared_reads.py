"""Let concurrent identical reads share one run without serving a stale answer.

A plain single-flight hands a late caller the result of a run that began BEFORE
the caller asked. For a status a client re-reads right after changing it (a login,
a settings write) that is the old answer. Here a caller that arrives while a run
is under way waits for it and then shares the NEXT one with everybody else who
arrived meanwhile, so:

* every caller's run started after the caller asked, exactly as if it had read
  alone; and
* however many callers pile up on a slow disk, at most one run is active per key.

Loop-confined: one instance per app (:func:`shared_reads`), used from that app's
event loop only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Hashable
from typing import Any, TypeVar

_T = TypeVar("_T")


class SharedReads:
    def __init__(self, *, concurrency: int | None = None) -> None:
        """Optionally limit read-heavy pollers across keys before submitting work.

        Bounded readers stay joinable while waiting for capacity. They can also
        withdraw a queued run when the last caller leaves. Once dispatched, a
        run owns its slot through completion: cancelling a thread's asyncio
        wrapper would leave the worker running outside the limit.
        """
        if concurrency is not None and concurrency < 1:
            raise ValueError("concurrency must be positive")
        self._slots = asyncio.Semaphore(concurrency) if concurrency is not None else None
        self._waiters: dict[asyncio.Task[Any], int] = {}
        self._running: dict[Hashable, asyncio.Task[Any]] = {}
        self._queued: dict[Hashable, asyncio.Task[Any]] = {}

    async def run(self, key: Hashable, read: Callable[[], Awaitable[_T]]) -> _T:
        """``await read()``, shared with every caller of ``key`` waiting for a run."""
        task = self._queued.get(key)
        if task is None:
            running = self._running.get(key)
            task = asyncio.ensure_future(self._run(key, running, read))
            # A caller that is cancelled leaves the shared run to the others, so
            # nobody may be left to collect a failure: read it here.
            task.add_done_callback(_consume_failure)
            if running is None and self._slots is None:
                self._running[key] = task
            else:
                self._queued[key] = task
        # Shielded: one client hanging up must not cancel everyone's read.
        if self._slots is None:
            return await asyncio.shield(task)
        self._waiters[task] = self._waiters.get(task, 0) + 1
        try:
            return await asyncio.shield(task)
        finally:
            self._waiters[task] -= 1
            if not self._waiters[task]:
                del self._waiters[task]
                if self._queued.get(key) is task:
                    # Remove before cancelling: a new caller must never join
                    # a task about to receive CancelledError.
                    del self._queued[key]
                    task.cancel()

    async def _run(
        self,
        key: Hashable,
        previous: asyncio.Task[Any] | None,
        read: Callable[[], Awaitable[_T]],
    ) -> _T:
        me = asyncio.current_task()
        assert me is not None
        acquired = False
        try:
            if previous is not None:
                # ``wait`` never raises the previous run's own failure here.
                await asyncio.wait({previous})
            if self._slots is not None:
                await self._slots.acquire()
                acquired = True
            # From here on a new caller is too late for this run.
            if self._queued.get(key) is me:
                self._running[key] = me
                del self._queued[key]
            return await read()
        finally:
            if acquired and self._slots is not None:
                self._slots.release()
            for table in (self._running, self._queued):
                if table.get(key) is me:
                    del table[key]


def _consume_failure(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


def shared_reads(app: Any) -> SharedReads:
    """``app``'s own instance, created on first use (tests build bare apps)."""
    reads = getattr(app.state, "shared_reads", None)
    if not isinstance(reads, SharedReads):
        reads = app.state.shared_reads = SharedReads()
    return reads
