"""Task-local worker choice for foreground session reads, not background refreshes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")
_Worker = Callable[..., Awaitable[Any]]
_worker: ContextVar[_Worker | None] = ContextVar("open_worker", default=None)


@contextmanager
def use_worker(worker: _Worker | None) -> Iterator[None]:
    """Share a server lane across nested reads without importing the server here.

    Only explicit ``offload`` sites opt in. An index scan started by an open
    still runs on its normal pool, even though tasks inherit their context.
    """
    token = _worker.set(worker)
    try:
        yield
    finally:
        _worker.reset(token)


async def offload(fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    worker = _worker.get() or asyncio.to_thread
    return await worker(fn, *args, **kwargs)
