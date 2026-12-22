"""A clock-free check that blocking work leaves the server's event loop free.

Wrap the blocking function: each call then waits until the loop has run one
callback scheduled from inside it. Called ON the loop that callback can never
run, so the wait times out and the call is recorded as blocking; called on a
worker thread it returns at once. No sleeps and no measured gaps, so a busy host
cannot turn a correct offload into a failure.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

#: Only a call that IS on the loop waits this long.
_WAIT_S = 5.0


class LoopProbe:
    """Build inside the running loop, then hand out functions wrapped by :meth:`wrap`."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self.calls: list[tuple[str, bool]] = []

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def probed(*args: Any, **kwargs: Any) -> Any:
            ticked = threading.Event()
            self._loop.call_soon_threadsafe(ticked.set)
            # Off the loop there is no deadlock to detect, so a loaded host gets
            # all the time it needs; on it, the short wait only proves the point.
            on_loop = threading.get_ident() == self._loop_thread
            self.calls.append((name, ticked.wait(_WAIT_S if on_loop else 60.0)))
            return fn(*args, **kwargs)

        return probed

    @property
    def blocked(self) -> list[str]:
        return [name for name, free in self.calls if not free]

    def names(self) -> set[str]:
        return {name for name, _free in self.calls}
