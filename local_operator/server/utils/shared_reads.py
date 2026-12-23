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
    def __init__(self) -> None:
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
            (self._running if running is None else self._queued)[key] = task
        # Shielded: one client hanging up must not cancel everyone's read.
        return await asyncio.shield(task)

    async def _run(
        self,
        key: Hashable,
        previous: asyncio.Task[Any] | None,
        read: Callable[[], Awaitable[_T]],
    ) -> _T:
        me = asyncio.current_task()
        assert me is not None
        try:
            if previous is not None:
                # ``wait`` never raises the previous run's own failure here.
                await asyncio.wait({previous})
                # From here on a new caller is too late for this run.
                self._running[key] = me
                self._queued.pop(key, None)
            return await read()
        finally:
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
