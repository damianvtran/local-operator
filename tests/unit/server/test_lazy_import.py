"""``import_off_loop`` resolves a deferred heavy import without stalling the loop.

The route handlers that keep heavy modules off ``server.app``'s import graph
(``tunnels.setup``, ``tunnels.report``, ``session.session`` ...) resolve them
through this helper. Before it existed, the first request to
``GET /v1/desktop/tunnel/setup`` imported ``tunnels.setup`` ON the event loop:
a SIGUSR2 dump (2026-12-27) caught the loop in ``importlib._bootstrap`` for
10.2 s with 11 other threads queued behind its module lock.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import sys
import threading
import types
from types import SimpleNamespace
from typing import Any

import pytest

import local_operator.server.utils.lazy_import as lazy_import
from local_operator.server.utils.lazy_import import import_off_loop


@pytest.mark.asyncio
async def test_cold_module_imports_on_a_worker_thread_while_the_loop_ticks(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold import runs on a worker thread; the event loop keeps running."""
    name = "lop_lazy_import_cold_probe"
    (tmp_path / f"{name}.py").write_text(
        "import threading, time\n"
        "IMPORT_THREAD = threading.get_ident()\n"
        "time.sleep(0.2)\n"
        "LOADED = True\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    loop_thread = threading.get_ident()
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    try:
        module = await import_off_loop(name)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        sys.modules.pop(name, None)

    assert module.LOADED is True
    assert module.IMPORT_THREAD != loop_thread
    # A synchronous import on the loop thread leaves 0 ticks: the ticker task is
    # never scheduled while the import blocks. Any tick proves the loop yielded.
    assert ticks >= 1, f"event loop starved during the cold import: {ticks} ticks"


@pytest.mark.asyncio
async def test_resident_module_returns_the_loaded_module_without_reimport(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "lop_lazy_import_resident_probe"
    counter = tmp_path / "imports.txt"
    (tmp_path / f"{name}.py").write_text(
        f"from pathlib import Path\n"
        f"p = Path({str(counter)!r})\n"
        f"p.write_text(p.read_text() + 'x' if p.exists() else 'x')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    try:
        first = await import_off_loop(name)
        second = await import_off_loop(name)
        assert first is second is sys.modules[name]
    finally:
        sys.modules.pop(name, None)
    assert counter.read_text() == "x"


@pytest.mark.asyncio
async def test_a_missing_module_raises_the_import_error_like_an_inline_import() -> None:
    with pytest.raises(ModuleNotFoundError):
        await import_off_loop("local_operator_no_such_module_for_lazy_import_test")


@pytest.mark.asyncio
async def test_resident_module_is_a_sys_modules_hit_with_no_thread_hop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resident, finished module costs one dict lookup — no import call, no worker."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a resident module went through importlib")

    monkeypatch.setattr(lazy_import, "importlib", SimpleNamespace(import_module=forbidden))
    module = await import_off_loop("local_operator.server.utils.lazy_import")

    assert module is lazy_import


@pytest.mark.asyncio
async def test_a_module_still_initialising_is_never_returned_from_the_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module another thread is importing (`spec._initializing`) is waited for
    on a worker thread via importlib, never handed out half-initialised."""
    name = "lop_lazy_import_initializing_probe"
    partial_spec = importlib.machinery.ModuleSpec(name, None)
    object.__setattr__(partial_spec, "_initializing", True)
    partial = types.ModuleType(name)
    partial.__spec__ = partial_spec
    finished = types.ModuleType(name)
    finished.__spec__ = importlib.machinery.ModuleSpec(name, None)
    seen: dict[str, Any] = {}

    def fake_import(module_name: str, *args: Any, **kwargs: Any) -> Any:
        seen["name"] = module_name
        seen["thread"] = threading.get_ident()
        return finished

    monkeypatch.setitem(sys.modules, name, partial)
    monkeypatch.setattr(lazy_import, "importlib", SimpleNamespace(import_module=fake_import))
    module = await import_off_loop(name)

    assert module is finished
    assert seen["name"] == name
    assert seen["thread"] != threading.get_ident()


@pytest.mark.asyncio
async def test_cold_import_rides_the_interactive_lane_when_given_a_request(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold import with a request (``request.app.state.executors``) runs on
    the foreground ``lop-io-fast`` pool, not the loop's default executor."""
    from local_operator.server.utils.executors import ServerExecutors

    name = "lop_lazy_import_lane_probe"
    (tmp_path / f"{name}.py").write_text(
        "import threading\nTHREAD_NAME = threading.current_thread().name\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    executors = ServerExecutors(interactive_workers=1)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(executors=executors)))
    try:
        module = await import_off_loop(name, request)
    finally:
        sys.modules.pop(name, None)
        executors.shutdown(wait=True, cancel_futures=True)

    assert module.THREAD_NAME.startswith("lop-io-fast")
