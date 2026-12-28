"""Resolve a heavy module on a worker thread instead of the event loop.

Deferring a ``from local_operator... import ...`` into an async route handler
keeps that module off the boot import graph (``tests/unit/test_import_graph.py``
pins the ones deliberately moved out of ``server.app``), but when the handler
runs the import itself the FIRST request to it pays the whole closure on the
event-loop thread. Measured on a loaded host right after ``server.app`` imported:
``tunnels.report`` 2.6 s, ``tunnels.setup`` +4.0 s, ``session.session`` 22 s.
A SIGUSR2 dump on 2026-12-27 caught the loop inside ``importlib._bootstrap``
importing ``tunnels.setup`` for ``GET /v1/desktop/tunnel/setup`` — a 10.2 s
watchdog stall with 11 other threads parked on the module lock behind it.

``import_off_loop`` keeps the import deferred and moves it to
``asyncio.to_thread``: the loop keeps serving requests (and paints) while the
worker thread waits on the import lock. A resident module still costs the
thread hop — deliberately, because ``sys.modules`` holds a module BEFORE its
body finishes executing, so a plain lookup could hand a half-initialised module
to a request racing the boot warm. ``importlib.import_module`` waits on the
module lock for the real thing.
"""

from __future__ import annotations

import asyncio
import importlib
from types import ModuleType


async def import_off_loop(name: str) -> ModuleType:
    """Return the module ``name``, importing it on a worker thread if cold.

    An import error propagates to the caller exactly as the inline
    ``from ... import ...`` it replaces would have raised it.
    """
    return await asyncio.to_thread(importlib.import_module, name)
