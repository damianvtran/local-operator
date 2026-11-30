"""The shared boot wait must observe adoption, not an empty worker list.

These small controls pin the harness itself. Real app coverage comes from the
pilot tests using it, optionally with LOP_TEST_SLOW_BOOT_WARM_S enabled.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.events import Key
from textual.widgets import Static

from tests.unit.tui.conftest import _drain_app, await_session_boot


class _Workers(list[Any]):
    def __init__(self, app: Any, *, adopt: bool) -> None:
        super().__init__([SimpleNamespace(group="session"), SimpleNamespace(group="unrelated")])
        self.app = app
        self.adopt = adopt
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def wait_for_complete(self, workers: list[Any]) -> None:
        # Unrelated long-lived workers must not become prerequisites for boot.
        assert [worker.group for worker in workers] == ["session"]
        self.entered.set()
        await self.release.wait()
        if self.adopt:
            self.app._session = object()


@pytest.mark.asyncio
async def test_the_wait_cannot_return_until_the_worker_finishes_and_adopts() -> None:
    app: Any = SimpleNamespace(_session=None)
    app.workers = workers = _Workers(app, adopt=True)
    waiter = asyncio.create_task(await_session_boot(app))
    try:
        await asyncio.wait_for(workers.entered.wait(), 5)
        assert not waiter.done()
        assert app._session is None
        workers.release.set()
        await asyncio.wait_for(waiter, 5)
        assert app._session is not None
    finally:
        workers.release.set()
        if not waiter.done():
            waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_completed_worker_without_adoption_does_not_pass() -> None:
    app: Any = SimpleNamespace(_session=None)
    app.workers = workers = _Workers(app, adopt=False)
    workers.release.set()
    with pytest.raises(AssertionError, match="no session was adopted"):
        await await_session_boot(app)


@pytest.mark.asyncio
async def test_no_worker_is_legal_only_when_adoption_already_happened() -> None:
    app: Any = SimpleNamespace(_session=None, workers=[])
    with pytest.raises(AssertionError, match="no session was adopted"):
        await await_session_boot(app)
    app._session = object()
    await await_session_boot(app)


class _AnimatedScrollApp(App[None]):
    """Minimal app whose key handler starts an animated scroll."""

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="scroller"):
            for i in range(100):
                yield Static(f"row {i}")

    def on_key(self, event: Key) -> None:
        if event.key == "e":
            self.query_one("#scroller", VerticalScroll).scroll_end(animate=True)


class _PruneTargetApp(App[None]):
    """Minimal app with a composite removable subtree (multi-tick prune)."""

    def compose(self) -> ComposeResult:
        with Vertical(id="target"):
            with Vertical():
                yield Static("leaf-a")
                yield Static("leaf-b")


@pytest.mark.asyncio
async def test_fast_press_keys_waits_for_key_triggered_animation() -> None:
    """``pilot.press`` under fast-pilot must settle key-triggered animations.

    Guards against ``fast_wait_for_idle`` letting ``App._press_keys`` inspect
    ``_animator.wait_until_complete()`` before the key event reaches ``on_key``
    and starts ``scroll_end(animate=True)``.
    """
    app = _AnimatedScrollApp()
    async with app.run_test(size=(40, 10)) as pilot:
        scroller = app.query_one("#scroller", VerticalScroll)
        assert scroller.max_scroll_y > 0
        assert scroller.scroll_y == 0

        await pilot.press("e")

        assert app._animator._complete_event.is_set()
        assert scroller.scroll_y == scroller.max_scroll_y


@pytest.mark.asyncio
async def test_fast_pilot_pause_waits_for_deferred_widget_removal() -> None:
    """A single ``pilot.pause()`` after ``widget.remove()`` must finish pruning."""
    app = _PruneTargetApp()
    async with app.run_test(size=(40, 10)) as pilot:
        target = app.query_one("#target", Vertical)
        assert target.is_attached

        target.remove()
        await pilot.pause()

        assert not target.is_attached


@pytest.mark.asyncio
async def test_drain_app_short_circuits_when_app_recorded_an_exception() -> None:
    """``_drain_app`` must exit immediately once ``app._exception`` is set.

    Matches stock ``Pilot._wait_for_screen()`` instead of spinning all 1024
    ticks on a stuck pump after a handler raises.
    """
    checks = 0

    class _AlwaysBusyQueue:
        def empty(self) -> bool:
            nonlocal checks
            checks += 1
            return False

    fake_screen = SimpleNamespace(
        walk_children=lambda with_self=True: [],
    )
    fake_app = SimpleNamespace(
        screen_stack=[fake_screen],
        screen=fake_screen,
        _exception=RuntimeError("boom"),
        _message_queue=_AlwaysBusyQueue(),
        _resize_timer=None,
        _resize_event=None,
    )

    await _drain_app(fake_app)

    assert checks == 0
