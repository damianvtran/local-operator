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
import sys
import threading
from types import SimpleNamespace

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
    # A synchronous import on the loop thread would leave ~0 ticks in 0.2 s.
    assert ticks >= 3, f"event loop starved during the cold import: {ticks} ticks"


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
async def test_resident_module_of_a_real_package_keeps_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fast path is still one importlib call: resident modules are not re-run."""
    calls: list[str] = []
    real = lazy_import.importlib.import_module

    def recording(name: str, *args: object, **kwargs: object):
        calls.append(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(lazy_import, "importlib", SimpleNamespace(import_module=recording))
    module = await import_off_loop("local_operator.server.utils.lazy_import")

    assert module is lazy_import
    assert calls == ["local_operator.server.utils.lazy_import"]
