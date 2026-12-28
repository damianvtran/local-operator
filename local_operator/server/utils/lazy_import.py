"""Resolve a deferred heavy module without importing it on the event loop.

Deferring a ``from local_operator... import ...`` into an async route handler
keeps that module off the boot import graph (``tests/unit/test_import_graph.py``
pins the ones deliberately moved out of ``server.app``), but when the handler
runs the import itself the FIRST request to it pays the whole closure on the
event-loop thread. Measured on a loaded host right after ``server.app`` imported:
``tunnels.report`` 2.6 s, ``tunnels.setup`` +4.0 s, ``session.session`` 22 s.
A SIGUSR2 dump on 2026-12-27 caught the loop inside ``importlib._bootstrap``
importing ``tunnels.setup`` for ``GET /v1/desktop/tunnel/setup`` — a 10.2 s
watchdog stall with 11 other threads parked on the module lock behind it.

``import_off_loop`` keeps the import deferred. A resident module returns
straight from ``sys.modules`` (single-digit µs, no thread hop). The one
exception is a module whose spec is still initialising: CPython sets
``spec._initializing = True`` before the module enters ``sys.modules`` and
clears it in ``finally`` after ``exec_module`` runs
(``importlib._bootstrap._load_unlocked``), so a request racing the boot warm —
or another request's cold import — must not be handed that half-initialised
object. Those, and cold modules, go through ``importlib.import_module`` on a
worker thread, which waits on the module lock and returns the finished module.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

from local_operator.server.utils.executors import run_interactive


async def import_off_loop(name: str, target: Any = None) -> ModuleType:
    """Return the module ``name``, importing it on a worker thread when cold.

    ``target`` is anything :func:`get_executors` accepts — a Starlette request,
    the app, a ``ServerExecutors`` — so a cold import rides the foreground
    ``interactive`` lane (``lop-io-fast``) instead of the loop's default
    executor; without it (unit tests, no lifespan) it falls back to
    ``asyncio.to_thread``. An import error propagates to the caller exactly as
    the inline ``from ... import ...`` it replaces would have raised it.
    """
    module = sys.modules.get(name)
    if module is not None and not getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return module
    return await run_interactive(target, importlib.import_module, name)
