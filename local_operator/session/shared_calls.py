"""One run at a time for an expensive read that many threads ask for at once.

The thread-side twin of ``server/utils/shared_reads.py``, with the same promise: a
caller that arrives while a run is under way does not get that run's answer, which
began before it asked. It waits, then shares the NEXT run with every other caller
that arrived meanwhile. So each answer is as fresh as a private run would have
been, and however many requests pile up, one thread at a time does the work
instead of all of them competing for the GIL over the same bytes.

Stdlib-only: the session catalogue is imported by light readers.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Any, Generic, TypeVar

_T = TypeVar("_T")


class _Run(Generic[_T]):
    __slots__ = ("done", "error", "value")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None


class SharedCalls(Generic[_T]):
    """Callers receive the SAME object: ``call`` must return something they share safely."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[Hashable, _Run[_T]] = {}
        self._queued: dict[Hashable, _Run[_T]] = {}

    def run(self, key: Hashable, call: Callable[[], _T]) -> _T:
        with self._lock:
            run = self._queued.get(key)
            leader = run is None
            previous = self._running.get(key) if leader else None
            if run is None:
                run = _Run()
                (self._running if previous is None else self._queued)[key] = run
        if not leader:
            run.done.wait()
            if run.error is not None:
                # Every sharer would have hit it; none may read a missing value.
                raise run.error
            return run.value
        try:
            if previous is not None:
                previous.done.wait()
                with self._lock:
                    # From here on a new caller is too late for this run.
                    self._running[key] = run
                    self._queued.pop(key, None)
            run.value = call()
            return run.value
        except BaseException as error:
            run.error = error
            raise
        finally:
            with self._lock:
                for table in (self._running, self._queued):
                    if table.get(key) is run:
                        del table[key]
            run.done.set()
