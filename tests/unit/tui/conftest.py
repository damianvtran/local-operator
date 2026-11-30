"""Hermetic environment and shared harnesses for the TUI suite.

Snapshot frames were captured with colour enabled and shimmer off; a caller
that exports NO_COLOR (a common developer default) would otherwise fail all
three snapshots for reasons that have nothing to do with the code under
test. The pins live in fixtures — scoped and reverted — instead of module
import time, so collection order never leaks environment into other suites.

This file also reclaims the temporary directories this suite allocates; see
``_reclaim_bare_mkdtemp`` for why the cleanup lives here rather than at the
~30 call sites that create them.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
import textual._wait as textual_wait_mod
import textual.app as textual_app_mod
import textual.pilot as textual_pilot_mod
from textual.app import App, ComposeResult
from textual.css.model import RuleSet
from textual.css.stylesheet import Stylesheet
from textual.drivers.headless_driver import HeadlessDriver
from textual.pilot import Pilot
from textual.widget import Widget

from local_operator.tui import animation
from local_operator.tui import theme as theme_mod
from local_operator.tui.settings import settings_reload
from local_operator.tui.widgets.transcript import TranscriptView

#: Whatever occupied ``tempfile.mkdtemp`` when this conftest was imported — in
#: practice the CPython original, since nothing in this venv patches it before
#: import, but the guarantee is "the import-time binding", not "the stdlib
#: function". If a plugin ever did patch it earlier, delegating here would
#: preserve that plugin's semantics rather than bypass them, which is the
#: behaviour we want either way.
#:
#: ``_reclaim_bare_mkdtemp`` delegates to THIS rather than to whatever occupies
#: the slot at setup time, which is what keeps wrappers from stacking: a test
#: that patches ``mkdtemp`` itself has its ``monkeypatch`` undone AFTER this
#: fixture (pytest resolves ``monkeypatch`` first, so it tears down later),
#: leaving OUR wrapper in the slot for the next test to capture as its "real"
#: function. Reading the live slot per test therefore grows the chain by one
#: layer per patching test — measured 2, 3, 4, 5, 6, 7 across six such tests,
#: and depth 60 on a 60-test storm; anchoring here holds it flat. Behaviour
#: survived the stack (every layer delegates), but the growth was unbounded
#: within a session.
_STDLIB_MKDTEMP = tempfile.mkdtemp

#: Backstop for :func:`await_session_boot`: how long a boot worker may run before
#: the wait calls it wedged. Generous on purpose -- it only ever fires on a
#: genuine hang, and a hang should fail the test, not the job's 25-minute ceiling.
BOOT_DEADLOCK_GUARD_S = 30.0

#: The real stylesheet, so styled tests exercise the shipped rules rather
#: than a convenient approximation of them.
TCSS_PATH = str(Path(theme_mod.__file__).parent / "local_operator.tcss")

#: Maximum entries held in the process-wide ``Stylesheet._parse_rules`` LRU
#: cache. One entry per (theme × ``local_operator.tcss``) plus ~30 widget
#: ``DEFAULT_CSS`` strings fits well under 256 entries (<5 MB per worker).
_STYLESHEET_PARSE_CACHE_MAX = 256

#: Active only while a test inside ``tests/unit/tui/`` is running AND did not
#: opt out via ``@pytest.mark.real_pilot_idle``. Toggled via pytest hooks
#: (never a per-test fixture parameter) so fixture-graph resolution and xdist
#: worksteal scheduling stay identical, and non-TUI tests sharing the same
#: worker process always run stock Textual ``wait_for_idle`` / ``Pilot.pause``.
_FAST_PILOT_ACTIVE = False


def pytest_configure(config: pytest.Config) -> None:
    """Register TUI-only markers without touching root ``pyproject.toml``."""
    config.addinivalue_line(
        "markers",
        "real_pilot_idle: opt a TUI test out of the fast dirty-aware pilot idle barrier",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    global _FAST_PILOT_ACTIVE
    _FAST_PILOT_ACTIVE = item.get_closest_marker("real_pilot_idle") is None


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    global _FAST_PILOT_ACTIVE
    _FAST_PILOT_ACTIVE = False


def _screen_needs_frame_flush(screen: Any) -> bool:
    """True when ``screen._on_timer_update()`` has real work to perform."""
    return bool(
        screen._layout_required
        or screen._scroll_required
        or screen._repaint_required
        or screen._dirty_widgets
        or screen._recompose_required
        or screen._callbacks
        or getattr(screen, "_next_callbacks", None)
    )


def _pumps_busy(app: Any, screen: Any) -> bool:
    """True if any pump in ``app``/``screen`` has pending work, mount, or prune."""
    pumps = [app, *screen.walk_children(with_self=True)]
    for pump in pumps:
        # Textual uses `textual._queue.Queue` (backed by a `deque` with
        # `.empty()` / `.qsize()`), not `asyncio.Queue`, so inspect `.empty()`,
        # `_pending_message`, and `_next_callbacks` (used by `call_next`,
        # including `App._prune`'s `AwaitRemove`) directly.
        if (
            not pump._message_queue.empty()
            or getattr(pump, "_pending_message", None) is not None
            or bool(getattr(pump, "_next_callbacks", None))
        ):
            return True
        if pump is not app and pump is not screen:
            closing = getattr(pump, "_closing", False)
            closed = getattr(pump, "_closed", False)
            # `Widget.mount()` adds the child to `_nodes` synchronously while its
            # compose/mount task takes 2-3 event-loop ticks before `_is_mounted`
            # flips True; waiting for that flip prevents returning mid-mount.
            if not getattr(pump, "_is_mounted", True) and not closing and not closed:
                return True
            # `Widget.remove()` calls `App._prune()`, which marks descendants
            # `_pruning=True` and closes their message loops asynchronously.
            # `_closed` flips True as soon as `_process_messages_loop()` exits,
            # BEFORE `Widget._message_loop_exit()` finishes pruning children,
            # running `Unmount`, and detaching from `parent._nodes` (`_task`
            # stays non-None until `_message_loop_exit()` completes).
            if (getattr(pump, "_pruning", False) or closing) and (
                not closed or getattr(pump, "_task", None) is not None
            ):
                return True
    return False


#: Fast disk-backed UI worker groups whose completion callbacks normally land
#: well inside stock Textual's 20 ms ``wait_for_idle`` window (~1–5 ms when
#: warm). Waiting briefly on them inside ``_drain_app`` preserves the contract
#: that ``pilot.pause()`` observes post-I/O UI state (e.g. sidebar pins,
#: ``SubagentView`` durable history reads started inside ``call_after_refresh``)
#: without stalling indefinitely on deliberately parked test doubles.
_SHORT_UI_WORKER_GROUPS = frozenset(
    {
        "sidebar-pin",
        "subagent-history",
        "viewer-read",
        "supplement-read",
        "tool-card-full-diff",
        "bridge-card-body",
        "ask-fleet",
        "ask-fleet-total",
        "quota-prewarm",
    }
)


def _short_ui_worker_pending(app: Any) -> bool:
    """True while a fast disk-backed UI worker (sidebar/history/viewer) is mid-flight.

    Stock Textual's 20 ms ``wait_for_idle`` sleep naturally outlasted these
    ~1–5 ms ``asyncio.to_thread`` workers (``_refresh_sidebar`` and
    :data:`_SHORT_UI_WORKER_GROUPS`), so callers that polled disk state or
    invoked ``sidebar.set_entries()`` / read ``SubagentView._history_ids``
    immediately after ``pilot.pause()`` never raced their completion callbacks.
    Bounding this wait tightly avoids stalling on deliberately parked test
    doubles while keeping real I/O workers settled even on a worker's first
    cold lazy-import call under xdist load.
    """
    if getattr(app, "_sidebar_refresh_pending", False):
        return True
    workers = getattr(app, "workers", None)
    if workers is not None:
        for worker in workers:
            if getattr(worker, "group", None) in _SHORT_UI_WORKER_GROUPS and getattr(
                worker, "is_running", False
            ):
                return True
    return False


#: Exact code object for ``asyncio.to_thread`` so ``_app_has_async_work`` can
#: detect in-flight thread-pool work (e.g. ``Session.prompt`` transcript
#: persistence before ``is_streaming`` flips True) with zero false positives on
#: parked ``Event.wait()`` / ``Queue.get()`` coroutines.
_TO_THREAD_CODE = asyncio.to_thread.__code__


def _has_active_to_thread() -> bool:
    """True when any non-current task on the running loop is inside ``asyncio.to_thread``."""
    cur = asyncio.current_task()
    for task in asyncio.all_tasks():
        if task is cur or task.done():
            continue
        frame: Any = task.get_coro()
        depth = 0
        while frame is not None and depth < 32:
            if getattr(frame, "cr_code", None) is _TO_THREAD_CODE:
                return True
            frame = getattr(frame, "cr_await", None)
            depth += 1
    return False


def _app_has_async_work(app: Any) -> bool:
    """True when background workers, mid-dispatch pumps, short one-shot timers,
    or session background tasks are actively in flight.

    Stock Textual's ``wait_for_idle(0)`` slept >=20 ms on every ``pilot.pause()``
    regardless of state. Checking these live indicators lets idle pauses return
    in ~0.03 ms while giving in-flight ``asyncio.to_thread`` handlers (such as
    clipboard reads), running Textual workers, short one-shot UI timers (such
    as progress-card minimum hold), and active session turns real wall time
    inside ``for _ in range(N): await pilot.pause()`` polling loops.
    """
    workers = getattr(app, "workers", None)
    if workers is not None and any(getattr(w, "is_running", False) for w in workers):
        return True
    session = getattr(app, "_session", None)
    if session is not None:
        if getattr(session, "is_streaming", False):
            return True
        bg_tasks = getattr(session, "_background_tasks", None)
        if bg_tasks and any(not t.done() for t in bg_tasks):
            return True
    interaction = getattr(app, "_interaction", None)
    if interaction is not None:
        conn_task = getattr(interaction, "connection_task", None)
        if conn_task is not None and not conn_task.done():
            return True
    sidebar_sources = getattr(app, "_sidebar_sources", None)
    if sidebar_sources:
        for src in sidebar_sources.values():
            conn_task = getattr(src, "connection_task", None)
            if conn_task is not None and not conn_task.done():
                return True
    if _has_active_to_thread():
        return True
    if not app.screen_stack:
        return False
    screen = app.screen
    for pump in (app, *screen.walk_children(with_self=True)):
        # A live pump is idle only while parked inside `ready_event.wait()`.
        # An empty `_waiters` deque on a running pump means `_dispatch_message`
        # (e.g. an async `on_paste` or action awaiting `asyncio.to_thread`) is
        # actively executing.
        task = getattr(pump, "_task", None)
        if task is not None and not task.done():
            queue = getattr(pump, "_message_queue", None)
            ready_event = getattr(queue, "ready_event", None) if queue is not None else None
            if ready_event is not None and not getattr(ready_event, "_waiters", None):
                return True
        # Active short one-shot timers (`repeat == 0`, interval < 1 s), such as
        # the paste progress-card minimum-hold retirement timer.
        timers = getattr(pump, "_timers", None)
        if timers:
            for timer in timers:
                tm_task = getattr(timer, "_task", None)
                tm_active = getattr(timer, "_active", None)
                if (
                    getattr(timer, "_repeat", None) == 0
                    and 0 < getattr(timer, "_interval", 0) < 1.0
                    and tm_task is not None
                    and not tm_task.done()
                    and tm_active is not None
                    and tm_active.is_set()
                ):
                    return True
    return False


async def _drain_app(app: Any, *, flush_screen: bool = True) -> None:
    """Deterministically drain multi-hop Textual message cascades and screen updates.

    WHY THIS EXISTS:
    Textual's stock ``wait_for_idle(0)`` sleeps >=20 ms per call, which masks
    multi-hop message cascades (``App -> Screen -> focused widget ->
    Widget.mount()/call_after_refresh()``) as well as ``App._resize_timer``
    (1/120 s). Simply replacing ``wait_for_idle`` with a single ``sleep(0)``
    returns while a ``Key`` event is still hopping from ``App`` to ``Screen``
    or while an async ``Widget.mount()`` compose task has not yet finished
    mounting.

    WHY ``screen.call_later(screen._on_timer_update)`` INSTEAD OF CALLING
    ``screen._on_timer_update()`` DIRECTLY:
    ``Screen._on_timer_update()`` schedules ``call_after_refresh()`` handlers
    via ``self.call_next(self._invoke_and_clear_callbacks)``, which only fires
    inside ``MessagePump._process_messages_loop()``'s ``finally`` block after
    a message is dispatched on ``screen``. Calling ``_on_timer_update()``
    outside the message pump leaves ``screen._next_callbacks`` stranded until
    an unrelated later message wakes ``screen``. Enqueuing it via
    ``screen.call_later(...)`` runs the flush inside ``screen``'s native
    message loop and ContextVar context in ~0.2 ms with zero sleeps.
    """
    loop = asyncio.get_running_loop()
    worker_waits = 0
    clean_streak = 0
    # Upper bound is only a safety net against infinite self-reposting widgets;
    # normal pauses exit on `clean_streak >= 3` (~0.03 ms). Bulk-append tests
    # (60–200+ widgets mounted in one loop) enqueue 150–600 pump messages that
    # drain at ~1 message per event-loop tick, so a tiny cap like 64 would
    # return mid-mount before layout and tail-scroll ever run.
    for _ in range(1024):
        await asyncio.sleep(0)
        if not app.screen_stack or getattr(app, "_exception", None) is not None:
            return
        if (
            getattr(app, "_resize_timer", None) is not None
            or getattr(app, "_resize_event", None) is not None
        ):
            clean_streak = 0
            app._check_resize()
            continue
        screen = app.screen
        if _pumps_busy(app, screen):
            clean_streak = 0
            continue
        if flush_screen and _screen_needs_frame_flush(screen):
            clean_streak = 0
            screen.call_later(screen._on_timer_update)
            continue
        if worker_waits < 125 and _short_ui_worker_pending(app):
            # Yield briefly (~2 ms slices, <=250 ms cap) for fast thread-pool
            # UI I/O workers (sidebar refresh/pin, subagent history) so their
            # post-I/O UI updates settle inside the same `pause()` even on a
            # worker's cold first lazy-import under xdist contention.
            worker_waits += 1
            clean_streak = 0
            await asyncio.sleep(0.002)
            continue
        # Do not declare the loop clean while `call_soon` callbacks or ready
        # tasks (e.g. instant-backoff `call_soon` retry chains) are still
        # queued to run on the immediate event-loop turn.
        if getattr(loop, "_ready", None):
            clean_streak = 0
            continue
        # Require 3 consecutive clean ticks (~0.03 ms total) so 1-2 tick
        # `asyncio.create_task()` handoffs (e.g. `run_action`, `Widget.mount`
        # compose, or `run_worker` startup) cannot slip through a single-tick
        # window where every message queue is momentarily empty.
        clean_streak += 1
        if clean_streak >= 3:
            break


@pytest.fixture(autouse=True, scope="session")
def _install_tui_harness_speedups() -> Iterator[None]:
    """Eliminate systemic Textual test-harness overhead across all TUI tests.

    WHY THIS LIVES HERE (PARAMETERLESS SESSION AUTOUSE):
    Adding per-test fixtures perturbs xdist ``worksteal`` scheduling (see
    ``_reclaim_bare_mkdtemp``). Keeping these two patches parameterless and
    session-scoped preserves collection order and every test's fixture closure
    while still running 100% real ``OperatorApp`` and real ``local_operator.tcss``.

    1. **Process-wide ``Stylesheet._parse_rules`` LRU cache**: Textual caches
       parsed ``RuleSet`` objects only per-``Stylesheet`` instance, so every
       ``App()`` re-tokenizes and re-parses the ~178 KB ``local_operator.tcss``
       plus ~27 widget ``DEFAULT_CSS`` sheets from scratch. ``RuleSet`` objects
       are immutable once parsed (Textual's own ``_parse_cache`` already returns
       the exact cached list across calls). Keying on
       ``(css, read_from, is_default_rules, tie_breaker, scope, sorted_vars)``
       isolates theme switches and custom variables, skips caching errored
       parses so CSS-error tests still raise, and returns a fresh ``list`` copy
       from an immutable tuple so callers cannot mutate cache state.

    2. **Deterministic dirty-aware fast ``wait_for_idle`` / ``Pilot.pause``**:
       Textual's stock ``wait_for_idle(0)`` sleeps >=20 ms (up to 1,000 ms under
       CI contention) on EVERY ``pilot.pause()``, TWICE per key in
       ``App._press_keys()``, and 3-4x per mouse/resize call. Replacing the
       CPU-load sleep with a yield plus a dirty-aware ``_on_timer_update()``
       before re-draining ``_wait_for_screen()`` flushes layout, repaints, and
       ``call_after_refresh()`` callbacks (e.g. ``AskPickerScreen`` focus
       transfer) deterministically without wasting wall-clock sleeps. Explicit
       numeric delays (``pilot.pause(0.05)``) and tests marked
       ``@pytest.mark.real_pilot_idle`` delegate unchanged to stock Textual.
    """
    from local_operator import session_factory as session_factory_mod
    from local_operator.tui.app import OperatorApp

    orig_parse_rules = Stylesheet._parse_rules
    orig_wait_for_idle = textual_wait_mod.wait_for_idle
    orig_pilot_pause = Pilot.pause
    orig_post_mouse_events = Pilot._post_mouse_events
    orig_press_keys = App._press_keys
    orig_headless_send = HeadlessDriver.send_message
    orig_warm_fn = session_factory_mod.warm_session_imports
    orig_warm_method = OperatorApp._warm_session_imports
    parse_cache: OrderedDict[tuple[Any, ...], tuple[RuleSet, ...]] = OrderedDict()

    def cached_parse_rules(
        self: Stylesheet,
        css: str,
        read_from: Any,
        is_default_rules: bool = False,
        tie_breaker: int = 0,
        scope: str = "",
    ) -> list[RuleSet]:
        vars_key = tuple(sorted(self._variables.items()))
        key = (css, read_from, is_default_rules, tie_breaker, scope, vars_key)
        cached = parse_cache.get(key)
        if cached is not None:
            parse_cache.move_to_end(key)
            return list(cached)
        rules = orig_parse_rules(
            self,
            css,
            read_from,
            is_default_rules=is_default_rules,
            tie_breaker=tie_breaker,
            scope=scope,
        )
        # Never cache rules carrying parse errors so error-reporting tests still
        # observe diagnostics cleanly.
        if not any(rule.errors for rule in rules):
            parse_cache[key] = tuple(rules)
            if len(parse_cache) > _STYLESHEET_PARSE_CACHE_MAX:
                parse_cache.popitem(last=False)
        return rules

    async def fast_wait_for_idle(
        min_sleep: float = textual_wait_mod.SLEEP_GRANULARITY,
        max_sleep: float = 1,
    ) -> None:
        if not _FAST_PILOT_ACTIVE:
            await orig_wait_for_idle(min_sleep, max_sleep)
            return
        await asyncio.sleep(0)

    def fast_headless_send(self: HeadlessDriver, message: Any) -> None:
        # Stock `HeadlessDriver.send_message` wraps `self._app._post_message`
        # (which only delegates to `self._app.post_message`) inside
        # `asyncio.run_coroutine_threadsafe`, putting every Pilot key/mouse
        # event into a 2-3 tick limbo where `app._message_queue` is still empty.
        # Posting directly when already on the app's loop queues the message
        # synchronously on tick 0 so `_drain_app` always observes it.
        if _FAST_PILOT_ACTIVE:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self._loop:
                self._app.post_message(message)
                return
        orig_headless_send(self, message)

    async def fast_press_keys(self: App[Any], keys: Iterable[str]) -> None:
        if not _FAST_PILOT_ACTIVE:
            await orig_press_keys(self, keys)
            return
        for key in keys:
            # Delegate one key at a time to Textual's exact key/char translation
            # and animator wait (which still traverses `textual.app.wait_for_idle`),
            # then drain the multi-hop message cascade and dirty screen flags so
            # subsequent keys or immediate test assertions see settled state.
            # Because `fast_wait_for_idle` yields a single tick, `orig_press_keys`
            # may check `_animator.wait_until_complete()` before the key reaches
            # `App -> Screen -> focused widget` and starts an animation (e.g.
            # `scroll_end(animate=True)`). Wait on the animator after draining
            # only when an animation is actually active (0 ms when idle).
            await orig_press_keys(self, (key,))
            await _drain_app(self)
            if (
                getattr(self, "_exception", None) is None
                and not self._animator._complete_event.is_set()
            ):
                await self._animator.wait_until_complete()
                await _drain_app(self)

    async def fast_pilot_pause(self: Pilot[Any], delay: float | None = None) -> None:
        if not _FAST_PILOT_ACTIVE or delay is not None:
            await orig_pilot_pause(self, delay)
            return
        # Still route through `textual.pilot.wait_for_idle` so spies asserting
        # that `Pilot.pause()` traverses the module-level barrier observe it.
        # `_drain_app` directly observes every pump's `_message_queue` and
        # `_next_callbacks`, strictly subsuming `Pilot._wait_for_screen()`
        # without injecting ~100 synthetic Callback messages per pause.
        await textual_pilot_mod.wait_for_idle(0)
        await _drain_app(self.app)
        if (
            getattr(self.app, "_exception", None) is None
            and not self.app._animator._complete_event.is_set()
        ):
            await self.app._animator.wait_until_complete()
            await _drain_app(self.app)
        # When real async work (a Textual worker, a mid-dispatch `to_thread`
        # handler, a short one-shot UI timer, or an active session turn) is in
        # flight, yield up to 30 ms in 2 ms slices before re-draining. Fast
        # `to_thread` calls settle in ~2 ms and idle apps cost 0 ms, while
        # `for _ in range(N): await pilot.pause()` polling loops still grant
        # OS threads and short timers real wall time without turning parked
        # background threads into multi-minute stalls.
        if getattr(self.app, "_exception", None) is None and _app_has_async_work(self.app):
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 0.030
            while loop.time() < deadline:
                await asyncio.sleep(0.002)
                await _drain_app(self.app)
                if getattr(self.app, "_exception", None) is not None or not _app_has_async_work(
                    self.app
                ):
                    break
            else:
                await _drain_app(self.app)

    async def fast_post_mouse_events(
        self: Pilot[Any],
        events: Any,
        widget: Any = None,
        offset: tuple[int, int] = (0, 0),
        button: int = 0,
        shift: bool = False,
        meta: bool = False,
        control: bool = False,
        times: int = 1,
    ) -> bool:
        # Stock `Pilot._post_mouse_events` snapshots `target_widget.region`
        # once before `MouseDown` and reuses those coordinates for `MouseUp`
        # and `Click`. If focus/boot relayout shifts `target_widget` off that
        # point between `MouseDown` and `Click` (e.g. `Editor` moving from
        # y=22 to y=25 while `AskPickerScreen` slides into y=22), sending
        # `Click` to the stale coordinate hits the wrong widget and steals
        # focus back. Re-anchoring to `target_widget.region` only when the
        # widget moved completely off `click_offset` prevents stray clicks on
        # neighboring widgets without double-clicking toggles that resize on
        # `Click`.
        if not _FAST_PILOT_ACTIVE or widget is None:
            return await orig_post_mouse_events(
                self,
                events,
                widget=widget,
                offset=offset,
                button=button,
                shift=shift,
                meta=meta,
                control=control,
                times=times,
            )
        await self.pause()
        app = self.app
        screen = app.screen
        target_widget = widget if isinstance(widget, Widget) else screen.query_one(widget)
        get_args = textual_pilot_mod._get_mouse_message_arguments
        message_arguments = get_args(
            target_widget,
            offset,
            button=button,
            shift=shift,
            meta=meta,
            control=control,
        )
        click_offset = textual_pilot_mod.Offset(message_arguments["x"], message_arguments["y"])
        if click_offset not in screen.size.region:
            raise textual_pilot_mod.OutOfBounds(
                "Target offset is outside of currently-visible screen region."
            )
        widget_at = None
        for chain in range(1, times + 1):
            for mouse_event_cls in events:
                await self.pause()
                if target_widget.is_attached and not target_widget.region.contains_point(
                    click_offset
                ):
                    refreshed = get_args(
                        target_widget,
                        offset,
                        button=button,
                        shift=shift,
                        meta=meta,
                        control=control,
                    )
                    refreshed_offset = textual_pilot_mod.Offset(refreshed["x"], refreshed["y"])
                    if refreshed_offset in screen.size.region:
                        message_arguments = refreshed
                        click_offset = refreshed_offset
                kwargs = message_arguments
                if mouse_event_cls is textual_pilot_mod.Click:
                    kwargs = {**kwargs, "chain": chain}
                if widget_at is None:
                    widget_at, _ = app.get_widget_at(*click_offset)
                event = mouse_event_cls(**kwargs)
                app.mouse_position = click_offset
                screen._forward_event(event)
        await self.pause()
        return widget_at is target_widget

    async def fast_warm_session_imports() -> None:
        # `_prepay_session_import_warmup` already imported `_WARM_IMPORTS` once
        # per worker, so running the stock `warm_session_imports()` in-place
        # preserves warm-before-factory ordering without bouncing a 0.01 ms
        # no-op through `ThreadPoolExecutor` (where fast `pilot.pause()` loops
        # would otherwise outrun an OS thread wake-up under xdist load).
        # Whenever a test monkeypatches `session_factory.warm_session_imports`
        # (e.g. thread-identity or `LOP_TEST_SLOW_BOOT_WARM_S` tests) or opts
        # into `@pytest.mark.real_pilot_idle`, delegate unchanged to the real
        # thread hop.
        if not _FAST_PILOT_ACTIVE or session_factory_mod.warm_session_imports is not orig_warm_fn:
            await orig_warm_method()
            return
        orig_warm_fn()

    Stylesheet._parse_rules = cached_parse_rules  # type: ignore[method-assign]
    textual_wait_mod.wait_for_idle = fast_wait_for_idle
    textual_app_mod.wait_for_idle = fast_wait_for_idle
    textual_pilot_mod.wait_for_idle = fast_wait_for_idle
    HeadlessDriver.send_message = fast_headless_send  # type: ignore[method-assign]
    App._press_keys = fast_press_keys  # type: ignore[method-assign]
    Pilot.pause = fast_pilot_pause  # type: ignore[method-assign]
    Pilot._post_mouse_events = fast_post_mouse_events  # type: ignore[method-assign]
    setattr(OperatorApp, "_warm_session_imports", staticmethod(fast_warm_session_imports))
    try:
        yield
    finally:
        Stylesheet._parse_rules = orig_parse_rules  # type: ignore[method-assign]
        textual_wait_mod.wait_for_idle = orig_wait_for_idle
        textual_app_mod.wait_for_idle = orig_wait_for_idle
        textual_pilot_mod.wait_for_idle = orig_wait_for_idle
        HeadlessDriver.send_message = orig_headless_send  # type: ignore[method-assign]
        App._press_keys = orig_press_keys  # type: ignore[method-assign]
        Pilot.pause = orig_pilot_pause  # type: ignore[method-assign]
        Pilot._post_mouse_events = orig_post_mouse_events  # type: ignore[method-assign]
        setattr(OperatorApp, "_warm_session_imports", staticmethod(orig_warm_method))
        parse_cache.clear()


@pytest.fixture(autouse=True, scope="session")
def _prepay_session_import_warmup() -> None:
    """Import the factory's heavy dependencies ONCE, before any test is timed.

    WHY THIS EXISTS. ``OperatorApp`` defaults to ``warm_session_imports=True``,
    so every boot and every ``/new``/``/reload``/``/resume`` transition runs
    ``_construct_session`` → ``_warm_session_imports`` →
    ``asyncio.to_thread(warm_session_imports)`` before the factory is awaited.
    That warm-up imports ``mcp``, ``httpx``, ``httpcore``, ``truststore`` and
    several ``local_operator`` modules — hundreds of milliseconds in a fresh
    test process, the same order as the ~700 ms the app's own docstring quotes.
    The absolute figure is not stable enough to pin (samples on this machine
    ranged from ~600 ms to ~1.6 s depending on load), and nothing here branches
    on it. What matters, and what reproduces, is the RATIO in the next
    paragraph.

    The tests that wait on the far side of a transition budget a fixed COUNT of
    event-loop turns (``_settle``'s ``tries``, ``MAX_PUMP_TURNS``), which is the
    right shape per AGENTS.md — a turn count survives contention that a
    wall-clock budget does not. But NOTHING relates that count to an import
    running in a worker thread: ``pilot.pause()`` yields to the message pump, it
    does not sleep, so ~60 turns can drain while the thread is still importing.
    Under CPU contention the import inflates and the turn budget does not, and
    the predicate is polled to exhaustion before the factory has been reached.
    Measured on clean ``origin/main`` under 8 busy-loop processes:
    ``test_new_starts_a_fresh_conversation`` and
    ``test_new_replaces_the_visible_ledger`` failed 6/10.

    WHY PRE-PAYING RATHER THAN DISABLING. ``warm_session_imports`` is
    ``importlib.import_module`` over a fixed tuple, so it is idempotent against
    ``sys.modules``: the first call in a process costs hundreds of milliseconds
    and every later call costs ~0.01 ms — a ratio of four to five orders of
    magnitude, which reproduced across machines and load levels even where the
    absolute first-call figure did not. The entire race is therefore the FIRST
    construction in each process, and which test that is depends on collection
    order and on xdist sharding — a lottery, not a property of the two tests
    that happen to lose it today. Paying it here, in session setup, collapses
    every in-test warm-up to a no-op hop while leaving the production path
    exactly as it ships: the app still calls the warm-up, still hops to a
    thread, still orders warm-then-factory. Passing ``warm_session_imports=False``
    at the ~1400 construction sites in this suite would instead delete that
    ordering from the code under test, and a fixture the test modules had to
    request would change what pytest resolves — which is the perturbation
    ``_reclaim_bare_mkdtemp`` above documents as having twice destabilised
    timing-sensitive pilot tests.

    Tests that assert ON the warm-up install their own fake and are unaffected:
    ``test_boot_warms_session_imports_before_awaiting_the_factory`` patches
    ``local_operator.session_factory.warm_session_imports`` and
    ``tests/unit/test_startup_imports.py`` patches
    ``OperatorApp._warm_session_imports``, so both still observe their own
    call ordering rather than this cache.
    """
    # Imported here, not at module scope: this conftest loads for every TUI
    # test, and `session_factory` pulls a non-trivial import cost of its own
    # (order of a hundred milliseconds, load-dependent) that only this fixture
    # needs.
    from local_operator.session_factory import warm_session_imports

    # Never raises by contract — an optional extra that is not installed is the
    # factory's problem to report, not a collection error for the whole suite.
    warm_session_imports()


async def await_session_boot(app: App[None]) -> None:
    """Block until the app's boot worker has adopted its session.

    WHY THIS EXISTS. ``on_mount`` hands ``_boot_session`` to
    ``run_worker(group="session")`` so first paint never waits on the factory,
    and that worker's first hop is ``_warm_session_imports`` -- a THREAD. A test
    that does ``await pilot.pause()`` once or twice and then reads the band, the
    roster or the transcript is therefore betting that the thread (plus the
    ``first_run_pending`` hops before it) finishes inside a fixed COUNT of loop
    turns. ``pilot.pause()`` yields to the message pump; it does not wait for a
    thread. On an idle laptop the thread wins by orders of magnitude, so the bet
    looks safe; on a loaded 4-vCPU runner it loses and the test reads an
    unadopted app (``'' == 'auto'``, ``set() == {'manager', 'sibling'}``).
    Reproduced deterministically by making ``warm_session_imports`` sleep 0.4 s:
    57 tests across seven files failed before the call was added.

    Waits on the worker, not on a clock, and asserts the premise instead of
    assuming it (the worker is dropped from the manager once it finishes, so an
    empty list is legitimate only if the session is already adopted -- see
    ``test_subagent_stats._booted``, which this generalises). The deadline is a
    backstop for a wedged factory, not the assertion.
    """
    workers = [w for w in app.workers if w.group == "session"]
    if workers:
        await asyncio.wait_for(app.workers.wait_for_complete(workers), BOOT_DEADLOCK_GUARD_S)
    assert getattr(app, "_session", None) is not None, (
        "no session worker is pending and no session was adopted -- the boot "
        "worker never ran, so waiting here would have waited on nothing"
    )


async def await_booted(app: App[None], pilot: Pilot[Any], turns: int = 3) -> None:
    """Block until the boot worker has ADOPTED the session, then settle.

    WHY NOT ``_settle`` ALONE. Three ``pilot.pause()`` turns yield to the message
    pump; they do not wait for the boot worker's ``_warm_session_imports`` thread
    hop. A test whose assertion depends on ``app._session`` (the owner contract
    keys on the ADOPTED session's id, the sidebar marks union the live session's
    count in, and a fleet door opened on the boot card mounts no
    ``AskQueueList``) is therefore betting the hop beats three turns. On a
    GIL-starved CI shard it loses: main run 44077850873, job 134039629936,
    ``_fleet_answer_starts_here(own) is True`` because ``current`` was ``""``.
    ``LOP_TEST_SLOW_BOOT_WARM_S=0.4`` reproduces it on any machine. Waiting on
    the worker (:func:`await_session_boot`) has no turn or clock budget to lose.

    THE TRAILING SETTLE IS FOR THE ADOPTION'S OWN UI WORK, not for the boot to
    finish. And the ``boot-card`` class on the screen is NOT an adoption signal,
    in either direction: the card stands down when a conversation starts, so an
    app whose synthetic session never starts one keeps ``boot-card boot`` for the
    whole test after a perfectly successful adoption (measured here). Do not wait
    on it; wait on the worker.
    """
    await await_session_boot(app)
    for _ in range(turns):
        await pilot.pause()


@pytest.fixture(autouse=True)
def _restore_theme() -> Iterator[None]:
    """Put the process-global theme back after every TUI test (#3409).

    ``theme.current_theme()`` is a module singleton, and several tests switch it
    on purpose (``app._apply_theme("light")`` and friends) without undoing it.
    Under xdist the next test on the same worker inherits that choice, so any
    expectation computed from ``semantic_color(...)`` before the app applies its
    own theme silently resolves against the neighbour's ramp — an order-
    dependent failure that no single-test rerun reproduces. Restoring here
    closes the leak for the whole suite instead of at each switching call site;
    same pattern as ``test_bindings.py``'s file-local fixture.
    """
    original = theme_mod.current_theme()
    yield
    theme_mod.set_theme(original)


#: Opt-in chaos knob for :func:`_slow_boot_warmup`: seconds the boot's import
#: warm-up thread is made to take. Unset (the default) changes nothing.
SLOW_BOOT_WARM_ENV = "LOP_TEST_SLOW_BOOT_WARM_S"


@pytest.fixture(autouse=True)
def _slow_boot_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the boot's warm-up thread slow, on demand, to find tests that bet on it.

    WHY. ``_prepay_session_import_warmup`` makes the warm-up a no-op in a green
    run, so a test that reads app state after a fixed count of ``pilot.pause()``
    turns instead of waiting on the boot worker passes everywhere except a
    loaded CI runner, where the thread hop takes longer than the turn budget.
    That is not reproducible on a quiet machine by running the test again.
    Setting ``LOP_TEST_SLOW_BOOT_WARM_S=0.4`` turns the loaded runner into a
    deterministic one: the warm-up sleeps that long in its thread, and every test
    that does not wait on the worker (``await_session_boot``) reads an unadopted
    app and fails the same way every time.

    Not on by default: it makes every boot slower, which a normal run has no use
    for. A test that asserts on the warm-up itself installs its own fake after
    this fixture and is unaffected.
    """
    raw = os.environ.get(SLOW_BOOT_WARM_ENV, "").strip()
    if not raw:
        return
    delay = float(raw)
    import time

    monkeypatch.setattr(
        "local_operator.session_factory.warm_session_imports", lambda: time.sleep(delay)
    )


@pytest.fixture(autouse=True)
def _reclaim_bare_mkdtemp() -> Iterator[None]:
    """Remove the ``tempfile.mkdtemp()`` dirs this suite abandons, per test.

    WHY THIS EXISTS. Five files here (``test_slash_echo``, ``test_team_chart``,
    ``test_slash_command_images``, ``test_paste_collapse``,
    ``test_credential_command``) build ``TeamRegistry``/``AgentRegistry`` roots
    from a bare ``tempfile.mkdtemp()`` and never remove them: 65 directories
    per serial run of ``tests/unit/tui``, unbounded in COUNT across runs. It is
    the residue of #564, which fixed the unbounded-in-SIZE evidence bundles
    (43,627 abandoned dirs / ~30 GB filled the operator's disk) and explicitly
    deferred this one.

    WHY IT IS A WRAPPER HERE AND NOT A FIXTURE AT THE CALL SITES. This leak has
    been fixed and reverted twice, both times for the same reason. Migrating
    the five files to a ``tmp_path``-backed ``scratch_dir`` fixture added
    fixture dependencies to those modules and perturbed xdist's ``worksteal``
    scheduling, landing an unrelated timing-sensitive pilot test
    (``test_app_pilot.py`` ::
    ``test_a_swap_leaves_the_ledger_matching_the_new_sessions_history``) in a
    failing window 4/4 in CI. A second attempt using a plain-function helper in
    ``tests/unit/tui/_scratch.py`` destabilised a different shard
    (``test_word_caret``, 2/2). Both were reverted.

    So the constraint this fix is written against is: **do not change what
    pytest collects, schedules, or resolves.** This fixture is autouse with no
    parameters, so it introduces no new fixture-graph edges and no per-test
    dependency on ``tmp_path``; the suite's other autouse fixture already makes
    every test in this package carry one. Collection, ordering, test ids and
    the per-test fixture closure are unchanged from the pre-fix tree — the only
    difference is that ``mkdtemp`` is a different function object while a test
    body runs.

    WHAT IT RECLAIMS, AND WHAT IT DELIBERATELY DOES NOT. The rule is by PARENT
    PATH, not by keyword: only allocations whose parent is the system temp root
    are tracked, which is exactly the bare ``mkdtemp()`` shape that leaks. That
    is what leaves ``dir=``-staged directories alone —
    ``TeamRegistry._save_team_locked`` stages a row under ``teams_dir`` and its
    backup under ``target.parent``, both outside the temp root, and sweeping
    either would delete a live registry's staging directory mid-write. Note the
    rule is deliberately about WHERE the directory landed rather than HOW it was
    asked for: an explicit ``mkdtemp(dir=<the temp root>)`` IS swept, because it
    is indistinguishable on disk from the bare call this reclaims, and a caller
    staging into the shared temp root has not opted out of cleanup.
    ``tempfile.TemporaryDirectory`` routes through ``mkdtemp`` and so is seen,
    but it removes itself first and the sweep below is then a no-op.
    ``tmp_path`` does not route through ``mkdtemp`` at all (pytest uses
    ``make_numbered_dir``), so it is untouched and keeps its own rotation.

    Sweeping per test rather than at process exit keeps the disk flat during a
    long run instead of only at the end of one, and attributes nothing across
    tests: the list is per-test state, so a directory is only ever removed by
    the test that allocated it.

    WHY THIS RECLAIMS RATHER THAN DETECTS, unlike the evidence suite's guard in
    ``tests/unit/evaluation/evidence/conftest.py``. That one can only DETECT: its
    leaks are created inside embedded subprocess scripts, which no in-process
    finalizer can reach, so failing the test is the only lever it has. These
    leaks are ordinary in-process allocations, so they can simply be reclaimed —
    and prevention beats detection here, because a new call site added later is
    cleaned up automatically instead of failing a test that a future author then
    has to remediate. There is deliberately no new detector test file to go with
    this: CI shards by ``sorted(glob('tests/unit/**/test_*.py'))`` with
    ``i % 5``, so adding ONE file re-indexes the files sorting after it into
    different shards (30 of 349 for a plausibly-named file here, up to ~100 for
    one sorting to the front) — scheduling churn this fix exists to avoid. The
    decisive reason, though, is that reclaiming PREVENTS by construction where a
    detector only reports: a bare ``mkdtemp()`` added later is cleaned up with
    no new test to maintain, and a detector folded into this conftest would have
    to assert on a temp root that concurrent sibling worktrees also write to,
    making it flaky by construction.

    To re-measure the leak (serial and private, so sibling worktrees cannot
    pollute the count). The expected count is whatever the CONTROL arm reports,
    not a number pinned here — it moves as call sites come and go; it was 65
    directories / 724 KB when this landed, and the invariant that matters is
    that this arm reports zero::

        T=/tmp/leakprobe; rm -rf $T; mkdir -p $T
        env -u NO_COLOR TERM=xterm-256color TMPDIR=$T \\
            .venv/bin/python -m pytest tests/unit/tui -q -p no:randomly -n0
        ls -1 $T | grep -v '^pytest-\\|data-gym-cache' | wc -l   # 0 here

    The ``grep -v`` is load-bearing, not decoration: pytest's own ``pytest-of-*``
    basetemp and tiktoken's ``data-gym-cache`` both live in the same directory
    and are not leaks. Dropping the filter when retyping the command is the
    fastest way to get a wrong answer out of it.
    """
    # Anchored to the import-time original, never to the live slot — see
    # ``_STDLIB_MKDTEMP`` for the stacking this avoids.
    real_mkdtemp = _STDLIB_MKDTEMP
    # Resolved once per test: comparing REAL paths keeps macOS's
    # /var -> /private/var symlink from making every parent comparison false.
    temp_root = os.path.realpath(tempfile.gettempdir())
    created: list[str] = []

    def tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        path = real_mkdtemp(*args, **kwargs)
        if os.path.realpath(os.path.dirname(path)) == temp_root:
            created.append(path)
        return path

    # Not `monkeypatch`: this fixture takes no parameters on purpose (see the
    # docstring), and `try`/`finally` restores on every exit path anyway.
    tempfile.mkdtemp = tracking_mkdtemp  # type: ignore[assignment]
    try:
        yield
    finally:
        # Restore only while we still own the slot: a test that patched
        # `mkdtemp` and has not yet had its own `monkeypatch` undone is holding
        # the slot legitimately, and clobbering it here would strip a patch the
        # test still expects to be in force.
        #
        # KNOWN LIMIT (review round 2, MINOR 2), latent and deliberately not
        # designed around: if a test that patches `mkdtemp` is the LAST one in
        # this package, this declines to restore, its `monkeypatch` then
        # reinstates our wrapper, and nothing afterwards removes it — an
        # out-of-package test would allocate into a `created` list nobody
        # sweeps. No test in `tests/unit/tui` patches `mkdtemp` today (the only
        # one in the repo is `tests/unit/test_agents.py`, another package), so
        # this is unreachable. The fix, should it ever bite, is to restore when
        # the slot is not ours but our wrapper is still reachable in the chain;
        # it is not applied now because it trades a real, measured guarantee for
        # a hypothetical one.
        if tempfile.mkdtemp is tracking_mkdtemp:
            tempfile.mkdtemp = real_mkdtemp  # type: ignore[assignment]
        for path in created:
            # A test that cleaned up after itself, or handed the directory to
            # something that did, is the normal case rather than an error.
            shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def hermetic_tui_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
    # Terminal-focus animation gating is a module global (it has to be: the
    # surfaces reading it are built at different times and one is not a
    # Widget). The suite shares a process, so a test that blurs the app would
    # otherwise leave every later test's timers at the reduced cadence.
    # Reverted here rather than in each test for the same reason the env pins
    # above are: a leak like this fails somewhere else entirely.
    animation.reset_animation_focus()
    # The display-flag cache is a module global for the same reason, and leaks
    # the same way (QA round 5, Q5-M1). Any test that writes a `display.*` key
    # and then reads one — the config-watch propagation tests do exactly that —
    # leaves the flag it wrote in `_cache`, which outlives its `tmp_path`. A
    # later test reading `motion_enabled()` or a glyph then sees another test's
    # config: `test_render_throttling.py` and `test_welcome.py` both fail that
    # way, and only when they land on the same xdist worker AFTER the polluter,
    # which is why it presents as a load flake rather than an ordering bug.
    # Reset BEFORE each test rather than after, so a test that populates the
    # cache cannot poison its successors no matter how it exits.
    settings_reload()
    # Pin the tool-row icon mode host-independently. `nerd_icons_enabled()` now
    # autodetects from terminal-emulator env markers (glyphs.py), so the icon a
    # row leads with depends on the HOST: a dev box in ghostty/cmux renders the
    # Nerd glyphs, a bare CI runner with no markers renders the ASCII fallback.
    # The rendering/snapshot tests here assert row CONTENT written against the
    # historical Nerd-on default, so without a pin they pass locally and fail on
    # CI (the plain `write` icon is `+`, which `test_unknown_counts_render_nothing`
    # asserts is absent). Seed a positive ghostty marker so the whole suite
    # renders in Nerd mode everywhere; the kill switch is cleared so a host that
    # exports it cannot force the opposite. Tests that exercise the detection
    # itself set their own markers/settings and override this within the test.
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NERD_ICONS", raising=False)
    monkeypatch.setenv("GHOSTTY_BIN", "/usr/bin/ghostty")
    # `WelcomeView` pins the opening tip from `TERM_PROGRAM` alone
    # (`terminals.is_apple_terminal` does not look at `GHOSTTY_BIN`). A host
    # running the suite inside Terminal.app would otherwise open every splash
    # on the paste tip and fail assertions that the first frame is `TIPS[0]`
    # (review round 1, F1). Tests that exercise the Apple_Terminal pin set
    # this themselves.
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    # `WelcomeView` also pins its opening tip on whether this device is in a mesh
    # at all (the mesh tip, `TIP_MESH`), and it reads that off DISK — an identity
    # file and the network records under this HOME. Every TUI test runs with an
    # isolated root, which is "never paired" by construction, so left alone the
    # whole suite would open on the mesh tip and fail the tests that assert the
    # still frame is `TIPS[0]` (the same shape the TERM_PROGRAM pin above has, one
    # rung down: a fact about the installation rather than about the code). What is
    # pinned is the READER — a device that has already paired — rather than the
    # gate, so the code under test stays real and the tests that exercise the gate
    # override this with their own state.
    from local_operator.tui.widgets.network_panel import NetworkLocal

    monkeypatch.setattr(
        "local_operator.tui.widgets.network_panel.capture_local",
        lambda root=None: NetworkLocal(
            device_id="d_00000000000000000000000000000000",
            device_name="this-device",
            identity_present=True,
            relay_state="",
        ),
    )
    # The splash starts a one-shot PyPI probe on mount. Unit tests must not
    # pay a 5 s timeout (or a real GET) for news they are not asserting.
    # Patch the worker, not ``check_latest``: ``/update`` needs the real
    # function so its own mocks can drive newer/same/error.
    monkeypatch.setattr(
        "local_operator.tui.app.OperatorApp._check_for_update",
        lambda self: None,
    )
    # On macOS, every isolated test HOME lacks ``.GlobalPreferences.plist``, so
    # ``OperatorApp.on_mount()`` -> ``resolve_language()`` otherwise spawns
    # ``/usr/bin/defaults read -g AppleLanguages`` (~110 ms/boot). Stubbing the
    # macOS fallback here keeps TUI boots fast and host-locale independent;
    # explicit OS locale detection tests live in ``tests/unit/i18n/`` and any
    # TUI locale test overrides config or ``LOP_LANG`` explicitly.
    monkeypatch.setattr(
        "local_operator.i18n.resolve._macos_defaults_language",
        lambda: None,
    )
    # The caret used to be pinned here too: `TextArea.cursor_blink` was patched
    # off for the whole suite because a blinking caret made whether a captured
    # frame contained one a coin flip, and the boot snapshot failed against a
    # file it had just regenerated. The product now ships a solid caret (see
    # `Editor.__init__`), so the pin is gone: a fixture that forces the
    # behaviour under test would make the editor's own caret tests vacuous, and
    # the strobe it hid from this suite was exactly the one users were seeing.


@pytest.fixture(autouse=True)
def restore_upstream_xterm_parser() -> Iterator[None]:
    """Hand the upstream parser class back after every test in this directory.

    ``local_operator.tui.run_tui`` installs ``terminal_modes``' pixel-mouse gate
    onto the CLASS ``XTermParser.parse_mouse_code``, and that patch is
    process-global by design — the driver builds its parser when the app starts,
    after the boot code has run, so there is no instance to patch instead. The
    suite shares a process, and more than one test here awaits the REAL
    ``run_tui`` (``test_app_pilot.py::test_run_tui_forwards_provider_controller``
    and ``test_logger_silence.py``), so without this every test that happened to
    land in that worker afterwards would run with the divisor forced off:
    ``test_pixel_mouse_latch.py`` asserts the COLLAPSED behaviour the gate
    exists to prevent, and the gate's own tests require a clean class to start
    from (they assert the install actually installed something).

    Teardown only, deliberately. An uninstall at setup time would race the
    ``gated`` fixture in ``test_pixel_mouse_gate.py``, which installs the gate
    FOR its test: depending on fixture order that would either be harmless or
    would strip the fixture's own patch. A leaked gate therefore survives at
    most the test that installed it, and every test starts clean — which is the
    property the sibling tests rely on.

    Directory scope is complete today, and that is checked rather than assumed:
    the three call sites that await the real ``run_tui`` are
    ``test_app_pilot.py::test_run_tui_forwards_provider_controller``,
    ``test_logger_silence.py`` and ``test_pixel_mouse_latch.py:646``, all in this
    directory (``test_cli_new.py``'s ``run_tui`` names are stand-ins installed on
    a fake TUI module). The leaked gate is process-global while this fixture's
    reach is the directory, and the directory covers all three: the third spawns
    its own subprocess with ``local_operator.tui.app`` stubbed, so it cannot leak
    the class patch into this process — harmless, and the scope is complete for
    the same reason as the other two. A new test OUTSIDE ``tests/unit/tui`` that
    awaits the real ``run_tui`` therefore needs this fixture hoisted to
    ``tests/conftest.py``, not copied — nothing here would fail, the leaked gate
    would just start affecting other workers' tests.

    Nothing is asserted here: this is a restore, and a test that wants to prove
    the parser is clean asserts it itself (``gated`` does).

    No-op on an already-clean class, so an ordinary test pays a dict lookup.

    The decoder factory is the second process-global patch with the same shape
    and the same reason: ``run_tui`` also points
    ``textual.drivers.linux_driver.getincrementaldecoder`` at
    ``input_decode``'s non-fatal decoder, so a test that awaits the real
    ``run_tui`` would otherwise leave every later test on this worker decoding
    stdin through it. Harmless in production and in most tests — the decoder is
    a strict superset of the stdlib one — but the decode tests have to start
    from the unpatched module to prove the install actually installs, exactly
    like the gate's tests above.
    """
    from local_operator.tui.input_decode import uninstall_nonfatal_stdin_decode
    from local_operator.tui.terminal_modes import uninstall_pixel_mouse_gate

    yield
    uninstall_pixel_mouse_gate()
    uninstall_nonfatal_stdin_decode()


class StyledTranscriptApp(App[None]):
    """A transcript under the REAL sheet and the real brand variables.

    Widget-level assertions answer "does this build the right content"; this
    app answers "does the shipped CSS then turn that content into the rows
    and colours we claim", which is a different question — and the one that
    catches height, spacing, and hover regressions that unit tests cannot
    see. Nothing else is mounted, so no other rule can interfere.
    """

    CSS_PATH = TCSS_PATH

    def get_css_variables(self) -> dict[str, str]:
        variables = super().get_css_variables()
        variables.update(theme_mod.tcss_variable_map())
        return variables

    def compose(self) -> ComposeResult:
        yield TranscriptView()


async def open_all_folds(view: Widget, pilot, *, rounds: int = 5) -> None:
    """Reveal every span the tool fold condensed, so ROW geometry can be measured.

    Slice 4 folds a settled run of tool rows under a bar (By turn's default), so
    a fixture that appends consecutive cards now paints one bar and hides the
    cards. The rows and the gaps between them are unchanged underneath — these
    suites are about those rows — but a hidden row has no painted lane or
    region, so they open the bars before they measure. Nested bars come out in
    passes: a run's bar reveals its same-tool sub-bar only once it is open.
    """
    from local_operator.tui.widgets.transcript import FoldBarBlock

    for _ in range(rounds):
        closed = [
            child
            for child in view.children
            if isinstance(child, FoldBarBlock) and not child.expanded
        ]
        if not closed:
            await pilot.pause()
            return
        for bar in closed:
            bar.activate()
        await pilot.pause()
        await pilot.pause()


#: Mirrored from ``local_operator.tui.app`` so this helper does not import
#: the app module (conftest loads for every TUI test). The match is pinned
#: by ``test_composer_markers_match_the_app``.
PROMPT_CHEVRON = "❯"
SHELL_CHEVRON = "$"


def composer_cells(app: App[None]) -> list[tuple[str, str | None, str | None]]:
    """(text, fg hex, bg hex) for every segment of the composer's row.

    Shared because the composer's focus state is not a widget attribute: a
    caret is a cell whose colours have been swapped, and the chevron's ink is
    a colour the stylesheet resolved. Both are only answerable from what the
    terminal was SENT, which is what ``render_strips`` returns.

    Located by ``#prompt-chevron``'s laid-out row rather than by scanning
    for a glyph. Bang-mode paints ``$`` instead of ``❯`` (#385), and ``$``
    is ordinary prose — a scan would steal the first dollar in the
    transcript. The widget's ``region.y`` is the compositor strip index
    (measured); the ``/resume`` picker is a pushed Screen, so while it is
    up the composer is genuinely off the frame and the raise is the honest
    answer rather than a missed row.
    """
    try:
        chevron = app.query_one("#prompt-chevron")
    except Exception as exc:
        raise AssertionError("the composer row is not on the frame at all") from exc
    y = chevron.region.y
    strips = list(app.screen._compositor.render_strips())
    if y < 0 or y >= len(strips):
        raise AssertionError("the composer row is not on the frame at all")
    cells = []
    for segment in strips[y]._segments:
        style = segment.style
        fg = style.color.get_truecolor().hex.lower() if style and style.color else None
        bg = style.bgcolor.get_truecolor().hex.lower() if style and style.bgcolor else None
        cells.append((segment.text, fg, bg))
    return cells


def caret_cells(cells: list[tuple[str, str | None, str | None]]) -> list[str]:
    """What the caret is sitting ON: cells drawn with its inverted ground.

    The TEXT is returned rather than a count because "is there a caret" and
    "is the caret eating a letter" are the two questions this app has got
    wrong, and only the second one needs the content.
    """
    caret_ground = theme_mod.semantic_color("fg").lower()
    return [text for text, _, bg in cells if bg == caret_ground]


def chevron_colour(cells: list[tuple[str, str | None, str | None]]) -> str | None:
    """The prompt marker's ink — `fg` while the composer has focus, else `dim`.

    NOT the accent (D5): green means a turn is live, and a marker that is lit
    in nearly every frame cannot also mean that. Focus is a brightness step in
    the same neutral ramp, which is a 3.86x luminance move against `dim` where
    the accent was 2.15x.
    """
    markers = {PROMPT_CHEVRON, SHELL_CHEVRON}
    # Exact cell, not a substring: `$` is ordinary prose, so a typed
    # `$ ls` on the same strip must not steal the marker's ink.
    return next(fg for text, fg, _ in cells if text.strip() in markers)


def painted_rows(app: App[None], widget: Widget) -> list[str]:
    """The text the terminal was SENT for ``widget``'s laid-out rows.

    WHY THIS EXISTS RATHER THAN A MODEL-STRING ASSERTION
    ====================================================

    A widget's own ``Text`` is what the code *intended*; this is what the user
    *sees*. The two diverge whenever the paint path clips, pads or drops — and
    on the settings footer and detail row they have now diverged three times in
    two commits, each time invisibly:

    * a shed ladder dropped a clause whole where it should have ellipsised;
    * a hint's ``·`` seam was suppressed on the wrong widget, rendering two
      hints as one word (``any keyenter``) while both substrings still matched;
    * a `height: 2` no-wrap row clipped its escape clause away with no mark
      while the model string carried it in full at every width.

    In all three the model string was CORRECT, so every substring assertion
    passed. A guard on these rows that reads the model is decorative.

    Sliced by ``widget.region`` rather than by scanning the frame for text,
    because the failures above are about POSITION and WIDTH: a scan would find
    ``esc cancels`` painted by some other widget and report a row that is
    actually blank. Blank rows are dropped so the caller does not have to know
    which row of a padded widget carries its text (``.settings-view-detail``
    and ``.settings-view-hints`` both pad one row down), and a widget that is
    off the frame or unpainted correctly yields ``[]`` rather than raising —
    "nothing was painted" is a legitimate and important answer, and it is
    exactly what a height-10 terminal produces.
    """
    strips = list(app.screen._compositor.render_strips())
    region = widget.region
    rows: list[str] = []
    for y in range(region.y, region.y + region.height):
        if not 0 <= y < len(strips):
            continue
        # Regions count terminal cells, not Unicode code points. Strip.crop
        # preserves that geometry when a sibling paints a wide glyph.
        text = strips[y].crop(max(0, region.x), max(0, region.right)).text.rstrip()
        if text.strip():
            rows.append(text)
    return rows


def painted_row(app: App[None], widget: Widget) -> str:
    """``painted_rows``' first non-blank row, or ``""`` when nothing painted."""
    rows = painted_rows(app, widget)
    return rows[0] if rows else ""
